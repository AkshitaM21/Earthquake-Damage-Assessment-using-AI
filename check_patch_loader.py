"""Development-only CPU loader checks. No training, predictions or test-image review."""
from pathlib import Path
import numpy as np
from xbddata import PatchDataset,ParentGroupedSampler,TorchPatchDataset,reconstruct_parent
from xbdprep.core import write_json,sha256


def main():
    index=Path('data/indexes/xbd_256_v1')
    paired=PatchDataset(index,'train'); post=PatchDataset(index,'train',mode='post')
    validation=PatchDataset(index,'validation')
    first=paired.rows[0]['parent_id']
    ids=[i for i,r in enumerate(paired.rows) if r['parent_id']==first]
    tiles=[]
    for i in ids:
        a,b=paired[i],post[i]
        np.testing.assert_array_equal(a['image'][3:],b['image'])
        np.testing.assert_array_equal(a['damage'],b['damage'])
        assert a['image'].dtype==np.float32 and a['damage'].dtype==np.int64
        assert np.array_equal(a['damage_valid'],a['damage']!=255)
        assert a['image'].min()>=0 and a['image'].max()<=1
        assert a['image'].shape==(6,256,256)
        tiles.append((paired.rows[i],a['image'][3:]))
    parent=paired.parents[first]
    restored=reconstruct_parent(tiles,parent['width'],parent['height'])
    images,_=paired._parent(first)
    np.testing.assert_array_equal(restored,images['post'].astype(np.float32)/255.0)
    v=validation[0]; assert v['split']=='validation'
    augmented=PatchDataset(index,'train',augment=True); augmented.set_epoch(2)
    a,b=augmented[ids[0]],augmented[ids[0]]
    for key in ('image','damage','damage_valid','building','localization_valid','joint_valid'):
        np.testing.assert_array_equal(a[key],b[key])
    order=list(ParentGroupedSampler(paired,shuffle=True))
    assert sorted(order)==list(range(len(paired)))
    # CPU data plumbing only: create no network, optimizer, weights, or CUDA tensors.
    import torch
    from torch.utils.data import DataLoader
    cpu=torch.Generator(device='cpu').manual_seed(2026)
    batch=next(iter(DataLoader(TorchPatchDataset(paired),batch_size=2,
                    sampler=ParentGroupedSampler(paired),num_workers=0,generator=cpu)))
    assert list(batch['image'].shape)==[2,6,256,256]
    assert batch['image'].device.type=='cpu' and batch['damage'].dtype==torch.int64
    assert batch['damage_valid'].dtype==torch.bool
    result={'status':'passed','ml_ran':False,'training_ran':False,'inference_ran':False,
            'test_images_loaded':0,'development_parent_reconstructed':first,
            'patches_reconstructed':len(ids),'training_sampler_patches':len(order),
            'torch_version':torch.__version__,'cpu_batch_shape':list(batch['image'].shape),
            'index_run_sha256':sha256(index/'run.json'),
            'script_sha256':sha256(__file__),'loader_sha256':sha256('xbddata.py')}
    write_json(index/'loader_checks.json',result); print(result)


if __name__=='__main__': main()
