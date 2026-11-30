"""Build a non-overlapping patch index only; never copy imagery or run ML."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from xbdprep.core import read_csv,read_json,write_csv,write_json,sha256
from xbddata import grid,FIELDS,SPLITS


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--processed',type=Path,default=Path('data/processed/xbd_v1'))
    parser.add_argument('--out',type=Path,default=Path('data/indexes/xbd_256_v1'))
    parser.add_argument('--size',type=int,default=256)
    args=parser.parse_args()
    if args.size<=0: raise ValueError('Positive patch size required')
    root=args.processed.resolve(); run=read_json(root/'run.json'); verification=read_json(root/'verification.json')
    digest=sha256(root/'manifest.csv')
    if run['status']!='complete' or not run['split_frozen'] or verification['status']!='passed':
        raise ValueError('Dataset not frozen and verified')
    if digest!=run['manifest_sha256'] or digest!=verification['manifest_sha256']:
        raise ValueError('Frozen manifest changed')
    raw=Path(run['raw_root'])
    if sha256(raw/'extraction.json')!=run['source_extraction_sha256']: raise ValueError('Extraction log changed')
    source={r['path']:r['sha256'] for r in read_json(raw/'extraction.json')['files']}
    audit={(r['original_partition'],r['pair_id']):r for r in read_json('outputs/full_subset_audit_v1/records.json')}
    parents={}; patches={s:[] for s in SPLITS}; groups=defaultdict(set)
    for row in read_csv(root/'manifest.csv'):
        if row['status']!='ready': continue
        split=row['split']
        if split not in SPLITS: raise ValueError('Unexpected eligible split')
        key=(row['original_partition'],row['pair_id']); info=audit[key]
        height,width,channels=info['pre']['shape']
        if channels!=3 or info['post']['shape']!=[height,width,3]: raise ValueError('Pair shape mismatch')
        parent_id=row['original_partition']+'__'+row['pair_id']
        if parent_id in parents: raise ValueError('Duplicate parent ID')
        for time in ('pre','post'):
            if source[row['images_'+time]]!=info[time]['sha256']: raise ValueError('Image audit/log mismatch')
        parents[parent_id]={**row,'width':width,'height':height,
                            'pre_image_sha256':source[row['images_pre']],
                            'post_image_sha256':source[row['images_post']]}
        patches[split].extend(grid(parent_id,split,row['geographic_group'],width,height,args.size))
        groups[row['geographic_group']].add(split)
    if any(len(v)>1 for v in groups.values()): raise ValueError('Geographic leakage')
    out=args.out.resolve()
    if root==out or root in out.parents or raw==out or raw in out.parents:
        raise ValueError('Keep indexes outside frozen/raw trees')
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/'run.json',{'status':'in_progress','ml_ran':False})
    write_json(out/'parents.json',parents)
    for split,rows in patches.items(): write_csv(out/(split+'.csv'),rows,FIELDS)
    result={'status':'complete','ml_ran':False,'processed_root':str(root),'raw_root':str(raw),
            'manifest_sha256':digest,'size':args.size,'stride':args.size,
            'parent_counts':dict(Counter(p['split'] for p in parents.values())),
            'patch_counts':{s:len(r) for s,r in patches.items()},
            'all_patches_retained':True,'label_based_sampling':False,
            'normalization':'Fixed RGB /255 only; no fitted statistics',
            'hashes':{name:sha256(out/name) for name in ['parents.json']+[s+'.csv' for s in SPLITS]},
            'source_hashes':{p:sha256(p) for p in ['build_patch_index.py','xbddata.py',
                'outputs/full_subset_audit_v1/records.json']}}
    write_json(out/'run.json',result); print(result)


if __name__=='__main__': main()
