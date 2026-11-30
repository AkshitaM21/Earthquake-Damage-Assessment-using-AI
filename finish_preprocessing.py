"""Extract verified subset, validate annotations, save masks and freeze manifests. No ML."""
import argparse
from collections import Counter
import io
import json
from pathlib import Path
import shutil
import tarfile
import sys
import importlib.metadata

import cv2
import numpy as np
from shapely import intersects_xy
from PIL import Image, ImageDraw

from inspect_archive import JoinedParts, describe
from extract_pilot import copy_exact
from xbdprep.core import read_csv, read_json, write_csv, write_json, sha256, source_path, read_rgb, load_features

POLICY = {
    'version':'1.0', 'boundary_tolerance_pixels':0.1,
    'padding':'Exact RGB zero components connected to any image border; 4-connectivity; no dilation',
    'coverage':'Joint pre/post valid coverage for all model comparisons; no coverage-based pair exclusion',
    'overlap':'Retain building union; ignore all multi-owner pixels for damage and instance supervision',
    'unknown':'Ignore damage severity only; retain localization',
    'subpixel':'Preserve vector and UID; record zero raster support; do not invent positive pixels',
    'invalid_annotation':'Quarantine whole pair, preserve membership and explicit reason; never silently repair',
    'alignment':'Original images and geometry; no warp',
    'cloud':'No automatic cloud exclusion; retain difficult imagery and disclose uncertainty',
    'test':'Keep all 193 target pair memberships; report quarantined/non-evaluable members explicitly',
    'patches':'Not generated; split and parent IDs must be inherited by future patches',
}


def border_padding(image):
    black=np.all(image==0,axis=2).astype(np.uint8)
    _, labels=cv2.connectedComponents(black,connectivity=4)
    ids=np.unique(np.concatenate([labels[0],labels[-1],labels[:,0],labels[:,-1]]))
    ids=ids[ids!=0]
    return np.isin(labels,ids)


def make_masks(features,width,height):
    count=np.zeros((height,width),np.uint32)
    bits=np.zeros((height,width),np.uint16)
    damage=np.zeros((height,width),np.uint8)
    instances=np.zeros((height,width),np.uint32)
    mapping=[]
    for n,(uid,geom,label) in enumerate(features,1):
        a,b,c,d=geom.bounds
        x0,y0=max(0,int(np.floor(a))),max(0,int(np.floor(b)))
        x1,y1=min(width,int(np.ceil(c))),min(height,int(np.ceil(d)))
        xx,yy=np.meshgrid(np.arange(x0,x1)+.5,np.arange(y0,y1)+.5)
        inside=intersects_xy(geom,xx,yy)
        count[y0:y1,x0:x1][inside]+=1
        bits[y0:y1,x0:x1][inside] |= 1 << (5 if label==255 else label)
        damage[y0:y1,x0:x1][inside]=label
        instances[y0:y1,x0:x1][inside]=n
        mapping.append({'instance_id':n,'uid':uid,'label':label,'raster_pixels':int(inside.sum())})
    overlap=count>1
    damage[overlap]=255; instances[overlap]=0
    conflict=overlap & ((bits & (bits-np.minimum(bits,1)))!=0)
    return {'building':(count>0).astype(np.uint8),'damage':damage,'instances':instances,
            'overlap':overlap.astype(np.uint8)},mapping,dict(overlap_pixels=int(overlap.sum()),
            conflicting_pixels=int(conflict.sum()),subpixel_objects=sum(x['raster_pixels']==0 for x in mapping))


def extract(raw, candidates, records, logpath):
    inventory=read_json('outputs/archive_inventory_v1/summary.json')
    root=Path(inventory['source_folder'])
    paths=[root/f'xview2_geotiff.tgz.part-a{x}' for x in 'abcdef']
    def unchanged():
        return [{'name':p.name,'bytes':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns} for p in paths]==inventory['parts']
    if not unchanged(): raise ValueError('Archive changed since inventory')
    sizes={r['path']:int(r['bytes']) for r in read_csv('outputs/archive_inventory_v1/inventory.csv')}
    wanted={}
    for row in candidates:
        record=records[(row['original_partition'],row['pair_id'])]
        for time in ('pre','post'):
            for kind in ('images','labels'):
                path=row[kind+'_'+time]
                wanted[path]=(sizes[path],record[time if kind=='images' else time+'_label']['sha256'])
    needed=sum(v[0] for v in wanted.values())
    if shutil.disk_usage(raw.parent).free < needed+10*2**30:
        raise ValueError('Need selected raw bytes plus 10 GiB working reserve')
    raw.mkdir(exist_ok=False)
    log={'status':'in_progress','files':[],'source_parts':inventory['parts'],'bytes':needed}
    write_json(logpath,log)
    try:
        with JoinedParts(paths) as joined, io.BufferedReader(joined) as stream:
            with tarfile.open(fileobj=stream,mode='r|gz') as archive:
                for member in archive:
                    if member.name not in wanted: continue
                    size,digest=wanted.pop(member.name)
                    if describe(member)['unsafe_path'] or not member.isfile() or size!=member.size:
                        raise ValueError('Archive member mismatch')
                    dest=source_path(raw,member.name); dest.parent.mkdir(parents=True,exist_ok=True)
                    with archive.extractfile(member) as src,dest.open('xb') as dst:
                        actual=copy_exact(src,dst,size)
                    if actual!=digest: raise ValueError('Hash mismatch: '+member.name)
                    log['files'].append({'path':member.name,'sha256':actual,'bytes':size})
                    if len(log['files'])%500==0:
                        write_json(logpath,log)
                        print(f'Extracted and verified {len(log["files"])} files',flush=True)
                    if not wanted: break
        if wanted or not unchanged(): raise ValueError('Incomplete extraction or changed archive')
        log['status']='complete'
    except BaseException as exc:
        log.update(status='incomplete',error=str(exc)); raise
    finally: write_json(logpath,log)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw',type=Path,default=Path('data/raw/xbd_selected_v1'))
    parser.add_argument('--out',type=Path,default=Path('data/processed/xbd_v1'))
    parser.add_argument('--reuse-extracted',action='store_true')
    args=parser.parse_args(); cv2.setNumThreads(1)
    candidates_path=Path('outputs/coverage_split_v1/split_candidates.csv')
    screened_path=Path('outputs/full_subset_audit_v1/screened_splits.csv')
    audit=read_json('outputs/full_subset_audit_v1/run.json')
    if audit['status']!='complete' or sha256(candidates_path)!=audit['candidates_sha256']:
        raise ValueError('Audit incomplete or candidate manifest changed')
    candidates=[r for r in read_csv(candidates_path) if r['proposed_split']!='unused']
    records={(r['original_partition'],r['pair_id']):r for r in read_json('outputs/full_subset_audit_v1/records.json')}
    screened={(r['original_partition'],r['pair_id']):r for r in read_csv(screened_path)}
    raw=args.raw.resolve(); out=args.out.resolve()
    if out==raw or raw in out.parents or out in raw.parents: raise ValueError('Separate raw/output trees required')
    if out.exists(): raise ValueError('Use a new processed output folder')
    raw.parent.mkdir(parents=True,exist_ok=True)
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/'policy.json',POLICY)
    run={'status':'in_progress','ml_ran':False,'split_frozen':False,'preprocessing_complete':False,
         'raw_root':str(raw),'policy_sha256':sha256(out/'policy.json'),
         'script_sha256':sha256(__file__),'screened_splits_sha256':sha256(screened_path),
         'dependencies':{n:importlib.metadata.version(n) for n in ('numpy','Pillow','shapely','tifffile','opencv-python')},
         'python':sys.version,'training_ran':False}
    write_json(out/'run.json',run)
    rows=[]; boundaries=[]; statistics=[]
    try:
        if args.reuse_extracted:
            log=read_json(raw/'extraction.json')
            if log['status']!='complete': raise ValueError('Cannot reuse incomplete extraction')
            expected={r[k] for r in candidates for k in ('images_pre','images_post','labels_pre','labels_post')}
            if {r['path'] for r in log['files']}!=expected: raise ValueError('Extraction membership changed')
            for f in log['files']:
                if sha256(source_path(raw,f['path']))!=f['sha256']: raise ValueError('Extracted file changed')
        else: extract(raw,candidates,records,raw/'extraction.json')
        (out/'pairs').mkdir(); (out/'review').mkdir()
        review_events=set()
        for index,row in enumerate(candidates):
            key=(row['original_partition'],row['pair_id']); split=screened[key]
            stem=row['original_partition']+'__'+row['pair_id']
            result={'pair_id':row['pair_id'],'original_partition':row['original_partition'],
                    'split':split['screened_split'],'geographic_group':split['geographic_group'],
                    'status':'ready','reason':'','mask_path':'',
                    **{k:row[k] for k in ('images_pre','images_post','labels_pre','labels_post')},
                    'joint_valid_fraction':'','mask_sha256':'','uid_sha256':''}
            if split['screened_split']=='quarantine':
                result.update(status='quarantined',reason=split['reason']); rows.append(result); continue
            images={t:read_rgb(source_path(raw,row['images_'+t])) for t in ('pre','post')}
            height,width=images['pre'].shape[:2]
            valid=~(border_padding(images['pre']) | border_padding(images['post']))
            result['joint_valid_fraction']=float(valid.mean())
            arrays={'joint_valid':valid.astype(np.uint8)}; maps={}; localstats=[]
            try:
                for time in ('pre','post'):
                    log=[]
                    _, features=load_features(source_path(raw,row['labels_'+time]),width,height,
                                             post=time=='post',boundary_tolerance=.1,boundary_log=log)
                    boundaries.extend({'pair_id':row['pair_id'],'time':time,**x} for x in log)
                    masks,mapping,stats=make_masks(features,width,height)
                    maps[time]=mapping
                    arrays[time+'_building']=masks['building']
                    arrays[time+'_localization_valid']=valid.astype(np.uint8)
                    arrays[time+'_instances']=masks['instances']
                    arrays[time+'_instance_valid']=(valid & ~masks['overlap'].astype(bool)).astype(np.uint8)
                    arrays[time+'_overlap']=masks['overlap']
                    if time=='post':
                        masks['damage'][~valid]=255
                        arrays['post_damage']=masks['damage']
                        arrays['post_damage_valid']=(masks['damage']!=255).astype(np.uint8)
                    stats.update(pair_id=row['pair_id'],time=time,split=result['split'],
                                 building_pixels=int(masks['building'].sum()),
                                 building_pixels_outside_joint_coverage=int((masks['building'].astype(bool)&~valid).sum()))
                    localstats.append(stats)
            except (ValueError,KeyError,TypeError) as exc:
                result.update(status='quarantined',reason='annotation_validation: '+str(exc))
                rows.append(result); continue
            if not valid.any():
                result.update(status='quarantined',reason='no_joint_coverage'); rows.append(result); continue
            target=out/'pairs'/f'{stem}.npz'
            np.savez_compressed(target,**arrays)
            write_json(target.with_suffix('.json'),maps)
            result.update(mask_path=str(target.relative_to(out)).replace('\\','/'),
                          mask_sha256=sha256(target),uid_sha256=sha256(target.with_suffix('.json')))
            rows.append(result); statistics.extend(localstats)
            # One deterministic source-development sample per event, never choose by apparent quality.
            event=row['event_id']
            if result['split'] in ('train','validation') and event not in review_events:
                review_events.add(event)
                overlay=images['post'].copy()
                overlay[~valid]=[255,0,255]
                overlay[arrays['post_building'].astype(bool)&valid]=[255,190,0]
                sheet=Image.new('RGB',(1536,550),'white')
                for n,im in enumerate((images['pre'],images['post'],overlay)):
                    sheet.paste(Image.fromarray(im).resize((512,512)),(n*512,38))
                ImageDraw.Draw(sheet).text((8,8),row['pair_id']+' | pre / post / building gold; coverage ignore magenta',fill='black')
                sheet.save(out/'review'/f'{event}.jpg')
            if (index+1)%100==0: print(f'Preprocessed {index+1}/{len(candidates)} pairs',flush=True)
        write_csv(out/'manifest.csv',rows,list(rows[0]))
        write_csv(out/'mask_statistics.csv',statistics,list(statistics[0]))
        write_json(out/'boundary_log.json',boundaries)
        groups={}
        for row in rows:
            if row['status']=='ready': groups.setdefault(row['geographic_group'],set()).add(row['split'])
        if any(len(v)>1 for v in groups.values()): raise ValueError('Cross-split group leaked')
        if sum(r['split']=='test' for r in rows)!=193: raise ValueError('Target membership changed')
        run.update(status='complete',preprocessing_complete=True,split_frozen=True,
                   pairs=len(rows),ready_counts=dict(Counter(r['split'] for r in rows if r['status']=='ready')),
                   quarantined_counts=dict(Counter(r['split'] for r in rows if r['status']!='ready')),
                   manifest_sha256=sha256(out/'manifest.csv'),
                   source_extraction_sha256=sha256(raw/'extraction.json'),
                   boundary_occurrences=len(boundaries),subpixel_objects=sum(s['subpixel_objects'] for s in statistics),
                   limitations=['Masks are internal supervision, not official benchmark targets',
                                'Cloud/label correctness not certified; no automatic warping',
                                'Padding estimate can remove legitimate border-connected dark pixels',
                                'Quarantined targets remain members and must be disclosed, never silently dropped'])
    except BaseException as exc:
        run.update(status='incomplete',error=f'{type(exc).__name__}: {exc}')
        raise
    finally: write_json(out/'run.json',run)
    print(json.dumps(run,indent=2),flush=True)


if __name__=='__main__': main()
