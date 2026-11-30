"""CPU patch loading for the frozen xBD dataset. No models, fitting or downloads."""
from collections import OrderedDict, defaultdict
from pathlib import Path
import numpy as np
from xbdprep.core import read_csv, read_json, sha256, source_path, read_rgb

SPLITS = ('train', 'validation', 'test')
FIELDS = ('patch_id','parent_id','split','geographic_group','x','y','width','height','size')


def grid(parent_id, split, group, width, height, size):
    if min(width,height,size)<=0: raise ValueError('Positive dimensions required')
    for y in range(0,height,size):
        for x in range(0,width,size):
            yield dict(patch_id=f'{parent_id}__x{x}_y{y}',parent_id=parent_id,split=split,
                       geographic_group=group,x=x,y=y,width=min(size,width-x),
                       height=min(size,height-y),size=size)


def crop_pad(array, row, fill=0):
    """Spatial axes are the last two; pad only the bottom/right image edges."""
    x,y,w,h,size=(int(row[k]) for k in ('x','y','width','height','size'))
    if min(x,y)<0 or min(w,h,size)<=0 or max(w,h)>size:
        raise ValueError('Invalid crop dimensions')
    if y+h>array.shape[-2] or x+w>array.shape[-1]: raise ValueError('Crop outside parent')
    result=np.full((*array.shape[:-2],size,size),fill,dtype=array.dtype)
    result[...,:h,:w]=array[...,y:y+h,x:x+w]
    return result


def synchronized_transform(arrays, rotation, flip_x, flip_y):
    result={}
    for key,array in arrays.items():
        a=np.rot90(array,int(rotation),axes=(-2,-1))
        if flip_x: a=np.flip(a,axis=-1)
        if flip_y: a=np.flip(a,axis=-2)
        result[key]=np.ascontiguousarray(a)
    return result


class PatchDataset:
    """Map-style NumPy dataset; bounded parent cache and source hash checks.

    image: float32 CHW [0,1], pre RGB then post RGB for paired mode.
    damage: int64 HW (0..4 or 255); validity arrays: bool HW.
    building: float32 HW post-event footprint. Always apply validity masks.
    """
    def __init__(self,index_root,split,mode='paired',augment=False,seed=2026,
                 cache_parents=1,processed_root=None,raw_root=None):
        if split not in SPLITS: raise ValueError('Unknown split')
        if mode not in ('paired','post'): raise ValueError('Unknown input mode')
        if augment and split!='train': raise ValueError('Augmentation is training-only')
        if not isinstance(cache_parents,int) or cache_parents<1: raise ValueError('Positive cache limit required')
        if seed<0: raise ValueError('Seed must be nonnegative')
        self.root=Path(index_root).resolve(); run=read_json(self.root/'run.json')
        if run['status']!='complete': raise ValueError('Incomplete patch index')
        for name in ('parents.json',split+'.csv'):
            if sha256(self.root/name)!=run['hashes'][name]: raise ValueError('Patch index changed: '+name)
        self.processed=Path(processed_root or run['processed_root']).resolve()
        self.raw=Path(raw_root or run['raw_root']).resolve()
        if sha256(self.processed/'manifest.csv')!=run['manifest_sha256']:
            raise ValueError('Frozen source manifest changed')
        self.parents=read_json(self.root/'parents.json')
        self.rows=read_csv(self.root/(split+'.csv'))
        for row in self.rows:
            parent=self.parents[row['parent_id']]
            if row['split']!=split or parent['split']!=split or parent['status']!='ready':
                raise ValueError('Cross-split or quarantined record')
            if row['geographic_group']!=parent['geographic_group']: raise ValueError('Group mismatch')
        self.split,self.mode,self.augment,self.seed=split,mode,augment,seed
        self.epoch=0; self.cache_limit=cache_parents; self.cache=OrderedDict()

    def __len__(self): return len(self.rows)

    def set_epoch(self,epoch):
        if not isinstance(epoch,int) or epoch<0: raise ValueError('Epoch must be a nonnegative integer')
        self.epoch=epoch

    def _parent(self,parent_id):
        if parent_id in self.cache:
            self.cache.move_to_end(parent_id); return self.cache[parent_id]
        p=self.parents[parent_id]; images={}
        times=('pre','post') if self.mode=='paired' else ('post',)
        for time in times:
            path=source_path(self.raw,p['images_'+time])
            if sha256(path)!=p[time+'_image_sha256']: raise ValueError('Raw image changed: '+str(path))
            a=read_rgb(path)
            if list(a.shape)!=[p['height'],p['width'],3]: raise ValueError('Unexpected image shape')
            images[time]=np.moveaxis(a,-1,0)
        maskpath=source_path(self.processed,p['mask_path'])
        if sha256(maskpath)!=p['mask_sha256']: raise ValueError('Mask changed')
        with np.load(maskpath,allow_pickle=False) as z:
            masks={k:z[k] for k in ('post_damage','post_damage_valid','post_building',
                                   'post_localization_valid','joint_valid')}
        if any(a.shape!=(p['height'],p['width']) for a in masks.values()):
            raise ValueError('Unexpected mask shape')
        value=(images,masks); self.cache[parent_id]=value
        while len(self.cache)>self.cache_limit: self.cache.popitem(last=False)
        return value

    def __getitem__(self,index):
        if not 0<=index<len(self): raise IndexError(index)
        row=self.rows[index]; images,masks=self._parent(row['parent_id'])
        source=np.concatenate([images[t] for t in ('pre','post')],axis=0) if self.mode=='paired' else images['post']
        arrays={'image':crop_pad(source,row).astype(np.float32)/255.0,
                'damage':crop_pad(masks['post_damage'],row,255).astype(np.int64),
                'damage_valid':crop_pad(masks['post_damage_valid'],row).astype(bool),
                'building':crop_pad(masks['post_building'],row).astype(np.float32),
                'localization_valid':crop_pad(masks['post_localization_valid'],row).astype(bool),
                'joint_valid':crop_pad(masks['joint_valid'],row).astype(bool)}
        if self.augment:
            rng=np.random.default_rng(np.random.SeedSequence([self.seed,self.epoch,int(index)]))
            arrays=synchronized_transform(arrays,int(rng.integers(4)),bool(rng.integers(2)),bool(rng.integers(2)))
        else: arrays={k:np.ascontiguousarray(v) for k,v in arrays.items()}
        return {**arrays,'patch_id':row['patch_id'],'parent_id':row['parent_id'],
                'geographic_group':row['geographic_group'],'split':self.split,
                'x':int(row['x']),'y':int(row['y']),'width':int(row['width']),'height':int(row['height']),
                'damage_supervised_pixels':int(arrays['damage_valid'].sum()),
                'localization_supervised_pixels':int(arrays['localization_valid'].sum())}


class ParentGroupedSampler:
    """Every patch once per epoch; keep each parent's patches together for disk locality."""
    def __init__(self,dataset,shuffle=False):
        if shuffle and dataset.split!='train': raise ValueError('Evaluation order must remain fixed')
        self.dataset=dataset; self.shuffle=shuffle
        groups=defaultdict(list)
        for i,row in enumerate(dataset.rows): groups[row['parent_id']].append(i)
        self.groups=list(groups.values())
    def __len__(self): return len(self.dataset)
    def __iter__(self):
        rng=np.random.default_rng(np.random.SeedSequence([self.dataset.seed,self.dataset.epoch,17]))
        order=rng.permutation(len(self.groups)) if self.shuffle else range(len(self.groups))
        for i in order:
            indices=self.groups[i]
            yield from (rng.permutation(indices).tolist() if self.shuffle else indices)


class TorchPatchDataset:
    """Optional CPU tensor adapter; import does not construct a model or use CUDA."""
    def __init__(self,dataset): self.dataset=dataset
    def __len__(self): return len(self.dataset)
    def __getitem__(self,index):
        import torch
        return {k:torch.from_numpy(v) if isinstance(v,np.ndarray) else v
                for k,v in self.dataset[index].items()}


def reconstruct_parent(tiles,width,height):
    """Stitch (patch-row, CHW prediction) pairs exactly once; no averaging or metrics."""
    output=None; coverage=np.zeros((height,width),np.uint8); parent_id=None
    for row,prediction in tiles:
        p=np.asarray(prediction)
        x,y,w,h,size=(int(row[k]) for k in ('x','y','width','height','size'))
        if p.ndim!=3 or p.shape[-2:]!=(size,size): raise ValueError('Expected CHW patch prediction')
        if min(x,y)<0 or min(w,h)<=0 or max(w,h)>size or x+w>width or y+h>height:
            raise ValueError('Invalid reconstruction bounds')
        if output is None:
            parent_id=row['parent_id']; output=np.zeros((p.shape[0],height,width),dtype=p.dtype)
        if row['parent_id']!=parent_id or p.shape[0]!=output.shape[0]: raise ValueError('Mixed parent/channels')
        if coverage[y:y+h,x:x+w].any(): raise ValueError('Duplicate or overlapping prediction patch')
        output[:,y:y+h,x:x+w]=p[:,:h,:w]; coverage[y:y+h,x:x+w]=1
    if output is None or not coverage.all(): raise ValueError('Incomplete parent reconstruction')
    return output
