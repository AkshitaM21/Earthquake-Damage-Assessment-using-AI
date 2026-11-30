"""Stream selected xBD members; audit images/labels and geographic leakage. No ML."""
import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import tarfile

import numpy as np
import tifffile
from shapely.geometry import box
from shapely.strtree import STRtree
from coverage_and_splits import bounds, coverage_masks
from inspect_archive import JoinedParts, describe
from xbdprep.core import read_csv, read_json, write_json, write_csv, sha256, new_output


def group_records(records, margin=0.001):
    """Join near/overlapping tile bounds and decoded-image duplicates transitively."""
    if margin < 0:
        raise ValueError('Negative geographic margin')
    parent=list(range(len(records)))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]; i=parent[i]
        return i
    def join(i,j):
        a,b=find(i),find(j)
        parent[max(a,b)]=min(a,b)
    shapes=[]; owners=[]; hashes={}
    for i,r in enumerate(records):
        for time in ('pre','post'):
            info=r[time]
            if info['bounds'] is None:
                raise ValueError('Missing supported geography: '+r['pair_id'])
            shapes.append(box(*info['bounds'])); owners.append(i)
            key=info['decoded_sha256']
            if key in hashes: join(i,hashes[key])
            hashes[key]=i
    tree=STRtree(shapes)
    for i,shape in enumerate(shapes):
        for j in tree.query(shape.buffer(margin),predicate='intersects'):
            join(owners[i],owners[int(j)])
    grouped=defaultdict(list)
    for i,r in enumerate(records): grouped[find(i)].append(r)
    output=[]
    for index,members in sorted(grouped.items()):
        roles={r['proposed_split'] for r in members}
        for r in members:
            role=r['proposed_split']; reason=''
            if role!='test' and 'test' in roles:
                role='quarantine'; reason='group_intersects_target_test'
            elif role=='train' and 'validation' in roles:
                role='quarantine'; reason='group_intersects_validation'
            output.append({'pair_id':r['pair_id'],'original_partition':r['original_partition'],
                'proposed_split':r['proposed_split'],'screened_split':role,
                'geographic_group':f'g{index:05d}','reason':reason})
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('outputs/full_subset_audit_v1'))
    args=parser.parse_args()
    source=read_json('outputs/archive_inventory_v1/summary.json')
    if source['status']!='complete': raise ValueError('Incomplete inventory')
    candidates_path=Path('outputs/coverage_split_v1/split_candidates.csv')
    candidates=[r for r in read_csv(candidates_path) if r['proposed_split']!='unused']
    root=Path(source['source_folder'])
    paths=[root/f'xview2_geotiff.tgz.part-a{x}' for x in 'abcdef']
    def unchanged():
        return [{'name':p.name,'bytes':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns} for p in paths]==source['parts']
    if not unchanged(): raise ValueError('Archive metadata changed since inventory')
    expected={r['path']:int(r['bytes']) for r in read_csv('outputs/archive_inventory_v1/inventory.csv')}
    wanted={}
    records=[]
    for i,row in enumerate(candidates):
        records.append({k:row[k] for k in ('pair_id','original_partition','proposed_split','event_id')})
        for time in ('pre','post'):
            for kind in ('images','labels'): wanted[row[kind+'_'+time]]=(i,time,kind)
    out=new_output(args.out,root)
    run={'status':'in_progress','ml_ran':False,'training_approved':False,'split_frozen':False,
         'script_sha256':sha256(__file__),'candidates_sha256':sha256(candidates_path),
         'group_margin_degrees':0.001,'selected_pairs':len(records)}
    write_json(out/'run.json',run)
    processed=0
    try:
        with JoinedParts(paths) as joined, io.BufferedReader(joined) as stream:
            with tarfile.open(fileobj=stream,mode='r|gz') as archive:
                for member in archive:
                    if member.name not in wanted: continue
                    if not member.isfile() or describe(member)['unsafe_path'] or member.size!=expected[member.name]:
                        raise ValueError('Archive member differs from inventory')
                    i,time,kind=wanted.pop(member.name)
                    with archive.extractfile(member) as f: payload=f.read()
                    if len(payload)!=member.size: raise ValueError('Truncated member')
                    digest=hashlib.sha256(payload).hexdigest()
                    if kind=='images':
                        with tifffile.TiffFile(io.BytesIO(payload)) as f:
                            page=f.pages[0]; array=page.asarray(); bbox=bounds(page)
                            tag=page.tags.get(42113)
                            nodata=str(tag.value).strip('\x00') if tag else None
                        valid,black=coverage_masks(array,float(nodata) if nodata else None)
                        imagehash=hashlib.sha256(str((array.shape,array.dtype.str)).encode()+array.tobytes()).hexdigest()
                        records[i][time]={'bounds':bbox,'shape':list(array.shape),'dtype':str(array.dtype),
                            'minimum':int(array.min()),'maximum':int(array.max()),'nodata':nodata,
                            'metadata_invalid_pixels':int((~valid).sum()),'zero_fraction':float(black.mean()),
                            'sha256':digest,'decoded_sha256':imagehash}
                    else:
                        data=json.loads(payload)
                        meta=data['metadata']; features=data['features']['xy']
                        if not isinstance(features,list): raise ValueError('Invalid features')
                        counts=Counter(f.get('properties',{}).get('subtype','unspecified') for f in features)
                        records[i][time+'_label']={'sha256':digest,'buildings':len(features),'classes':dict(counts),
                            'capture_date':meta.get('capture_date'),'catalog_id':meta.get('catalog_id'),
                            'width':meta.get('width'),'height':meta.get('height')}
                    processed+=1
                    if processed%200==0: print(f'Audited {processed}/{len(candidates)*4} selected members',flush=True)
                    if not wanted: break
        if wanted: raise ValueError(f'{len(wanted)} members missing')
        if not unchanged(): raise ValueError('Archive changed during scan')
        for r in records:
            if r['pre']['shape']!=r['post']['shape']: raise ValueError('Pair shape mismatch')
            for time in ('pre','post'):
                h,w,_=r[time]['shape']
                if [r[time+'_label']['height'],r[time+'_label']['width']] != [h,w]:
                    raise ValueError('Label dimensions disagree')
        write_json(out/'records.json',records)
        screened=group_records(records)
        write_csv(out/'screened_splits.csv',screened,list(screened[0]))
        run.update(status='complete',members=processed,screened_counts=dict(Counter(r['screened_split'] for r in screened)),
            geographic_groups=len({r['geographic_group'] for r in screened}),
            images_with_zero_pixels=sum(r[t]['zero_fraction']>0 for r in records for t in ('pre','post')),
            limitations=['Cloud coverage and polygon integrity not fully audited',
                        'Decoded duplicate and geographic checks do not prove absence of all near duplicates',
                        'Angular proximity margin is not a uniform metre buffer',
                        'No patch generation or model selection authorized by this report'])
    except BaseException as exc:
        run.update(status='incomplete',error=f'{type(exc).__name__}: {exc}')
        raise
    finally: write_json(out/'run.json',run)
    print(json.dumps(run,indent=2),flush=True)


if __name__=='__main__': main()
