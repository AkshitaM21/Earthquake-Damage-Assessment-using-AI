"""Create fixed-seed YOLO damage boxes from original training/validation polygons."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from xbddata import PatchDataset
from xbdprep.core import load_features, source_path, sha256, read_rgb

OUT = Path('data/yolo_1000_v1')

def main():
    OUT.mkdir(parents=True, exist_ok=False)
    report = {'status':'running','seed':2026,'test_images_loaded':0,
              'policy':'Exclude whole images with unknown severity; retain empty images; boxes are polygon envelopes with boundary tolerance 0.1 pixel clamped to image edges.',
              'images':[], 'excluded':[]}
    def save():
        (OUT/'manifest.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    save()
    groups = {}
    for split, count, folder in [('train',1000,'train'),('validation',100,'val')]:
        ds = PatchDataset('data/indexes/xbd_256_v1',split)
        candidates = sorted({r['parent_id'] for r in ds.rows})
        np.random.default_rng(2026).shuffle(candidates)
        groups[split] = set()
        for sub in ('images','labels'):
            (OUT/sub/folder).mkdir(parents=True)
        selected=0
        for pid in candidates:
            p=ds.parents[pid]
            label_path=source_path(ds.raw,p['labels_post'])
            _, features=load_features(label_path,p['width'],p['height'],True,boundary_tolerance=0.1)
            if any(label==255 for _,_,label in features):
                report['excluded'].append({'parent_id':pid,'reason':'unknown severity','split':split})
                continue
            image_path=source_path(ds.raw,p['images_post'])
            if sha256(image_path)!=p['post_image_sha256']:
                raise ValueError('Source image changed')
            lines=[]; counts=[0]*4
            for uid,geometry,label in features:
                x0,y0,x1,y1=geometry.bounds
                x0=max(0,x0); y0=max(0,y0); x1=min(p['width'],x1); y1=min(p['height'],y1)
                box=[(x0+x1)/2/p['width'],(y0+y1)/2/p['height'],(x1-x0)/p['width'],(y1-y0)/p['height']]
                assert all(0<=v<=1 for v in box) and min(box[2:])>0 and 1<=label<=4
                lines.append(str(label-1)+' '+' '.join(f'{v:.9f}' for v in box))
                counts[label-1]+=1
            image_out=OUT/'images'/folder/(pid+'.png')
            Image.fromarray(read_rgb(image_path)).save(image_out)
            text_out=OUT/'labels'/folder/(pid+'.txt')
            text_out.write_text('\n'.join(lines)+'\n' if lines else '',encoding='utf-8')
            report['images'].append(dict(parent_id=pid,split=split,geographic_group=p['geographic_group'],
                class_box_counts=counts,source_image_sha256=sha256(image_path),source_annotation_sha256=sha256(label_path),
                image_sha256=sha256(image_out),label_sha256=sha256(text_out)))
            groups[split].add(p['geographic_group']); selected+=1
            if selected%100==0:
                save(); print(split,selected,'/',count,flush=True)
            if selected==count: break
        if selected!=count: raise ValueError(f'Only {selected} eligible {split} images')
    assert not groups['train'] & groups['validation']
    (OUT/'data.yaml').write_text('path: '+json.dumps(OUT.resolve().as_posix())+'\ntrain: images/train\nval: images/val\nnames:\n  0: no-damage\n  1: minor-damage\n  2: major-damage\n  3: destroyed\n',encoding='utf-8')
    report['status']='complete'; save()
    print('YOLO dataset complete',flush=True)

if __name__=='__main__': main()
