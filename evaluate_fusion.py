"""Fixed-rule validation ablation. Never loads earthquake target-test imagery."""
import os, json, time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.environ['YOLO_CONFIG_DIR']=str(ROOT/'outputs/yolo_settings')
import numpy as np
import torch
from PIL import Image, ImageDraw
from ultralytics import YOLO
from ultralytics.engine.validator import BaseValidator
from ultralytics.utils.metrics import box_iou, ap_per_class
from xbddata import PatchDataset, reconstruct_parent
from xbdmodel import build_model
from xbdprep.core import sha256, source_path
from demo_pipeline import export_map, COLORS

OUT=ROOT/'outputs/fusion_evaluation_v1'

def matches(boxes, classes, truth_boxes, truth_classes):
    if not len(boxes) or not len(truth_boxes): return np.zeros((len(boxes),10),bool)
    helper=type('Matcher',(),{'iouv':torch.linspace(.5,.95,10)})()
    return BaseValidator.match_predictions(helper,torch.tensor(classes),torch.tensor(truth_classes),
        box_iou(torch.tensor(truth_boxes,dtype=torch.float32),torch.tensor(boxes,dtype=torch.float32))).numpy()

def summarize(records):
    tp=np.concatenate([r['tp'] for r in records]); conf=np.concatenate([r['conf'] for r in records])
    cls=np.concatenate([r['cls'] for r in records]); truth=np.concatenate([r['truth'] for r in records])
    result=ap_per_class(tp,conf,cls,truth)
    ap=result[5]; ids=result[6]
    per=[]
    for c in range(4):
        keep=(cls==c)&(conf>=.25); correct=int(tp[keep,0].sum()); n=int(keep.sum()); support=int((truth==c).sum())
        precision=correct/n if n else 0; recall=correct/support if support else 0
        idx=np.flatnonzero(ids==c)
        per.append(dict(class_id=c,support=support,predictions=n,true_positive=correct,
            precision=precision,recall=recall,f1=2*precision*recall/(precision+recall) if precision+recall else 0,
            AP50=float(ap[idx[0],0]) if len(idx) else 0,AP50_95=float(ap[idx[0]].mean()) if len(idx) else 0))
    return dict(mAP50=float(ap[:,0].mean()),mAP50_95=float(ap.mean()),
                fixed_confidence=.25,fixed_IoU=.5,per_class=per)

def fuse(boxes, conf, cls, loc, severity, valid):
    """Reject unsupported boxes; combine declared score proxy with U-Net probabilities."""
    kept=[]
    for i,(box,score,c) in enumerate(zip(boxes,conf,cls)):
        x0,y0=np.floor(box[:2]).astype(int); x1,y1=np.ceil(box[2:]).astype(int)
        x0=max(0,x0); y0=max(0,y0); x1=min(loc.shape[1],x1); y1=min(loc.shape[0],y1)
        v=valid[y0:y1,x0:x1]
        if not v.any(): continue
        local=loc[y0:y1,x0:x1][v]
        if local.mean()<.5: continue
        probs=severity[:,y0:y1,x0:x1][:,v]
        mean=(probs*local).sum(1)/local.sum()
        # Post-NMS YOLO exposes only winning class/score: this is a declared proxy,
        # not its unavailable full probability vector or calibrated confidence.
        proxy=np.full(4,(1-score)/3); proxy[int(c)]=score
        combined=.5*proxy+.5*mean
        label=int(combined.argmax()); combined_score=float(score*combined[label])
        kept.append((i,label,combined_score))
    kept.sort(key=lambda x:-x[2])
    return (boxes[[i for i,_,_ in kept]],np.array([s for _,_,s in kept]),
            np.array([c for _,c,_ in kept],dtype=int))

def main():
    OUT.mkdir(exist_ok=False)
    state=json.loads((ROOT/'outputs/yolo_extended_v1/status.json').read_text())
    assert state['status']=='complete'
    torch.set_num_threads(2)
    data=ROOT/'data/yolo_1000_v1'; manifest=json.loads((data/'manifest.json').read_text())
    ids=sorted(r['parent_id'] for r in manifest['images'] if r['split']=='validation')
    assert len(ids)==100
    samples=set(np.random.default_rng(2026).choice(ids,3,replace=False).tolist())
    config=json.loads((ROOT/'configs/model_paired_v1.json').read_text())
    ds=PatchDataset(config['index_root'],'validation',mode='paired')
    groups={pid:[] for pid in ids}
    for i,row in enumerate(ds.rows):
        if row['parent_id'] in groups: groups[row['parent_id']].append(i)
    detector_path=ROOT/'outputs/yolo_extended_v1/train/weights/best.pt'
    unet_path=ROOT/'outputs/train_paired_pilot_v1/best.pt'
    unet=build_model(config).cuda(); unet.load_state_dict(torch.load(unet_path,map_location='cpu',weights_only=True)['model']); unet.eval()
    detector=YOLO(str(detector_path))
    report=dict(status='running',test_images_loaded=0,images_completed=0,
        yolo_sha256=sha256(detector_path),unet_sha256=sha256(unet_path),code_sha256=sha256(__file__),
        rule='mean U-Net localization >=0.5 in valid box; equal blend of localization-weighted U-Net severity and YOLO top-score/uniform-remainder proxy; fused score=YOLO score times winning blended score',
        limitations='Fixed exploratory rule. Validation reused for checkpoint selection. No calibrated probabilities or independent test claim.',
        predictions=[],latencies=[])
    def save(): (OUT/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    save(); stats={k:[] for k in ('yolo_only','fused')}
    for n,pid in enumerate(ids):
        parent=ds.parents[pid]; source=data/'images/val'/(pid+'.png')
        torch.cuda.synchronize(); start=time.perf_counter()
        pred=detector.predict(str(source),imgsz=640,device=0,conf=.001,iou=.7,max_det=1000,verbose=False)[0]
        torch.cuda.synchronize(); detector_seconds=time.perf_counter()-start
        boxes=pred.boxes.xyxy.cpu().numpy(); conf=pred.boxes.conf.cpu().numpy(); cls=pred.boxes.cls.cpu().numpy().astype(int)
        order=np.argsort(-conf,kind='stable'); boxes,conf,cls=boxes[order],conf[order],cls[order]
        start=time.perf_counter(); tiles=[]
        with torch.inference_mode():
            for i in groups[pid]:
                s=ds[i]; output=unet(torch.from_numpy(s['image'][None]).cuda())
                tiles.append((ds.rows[i],torch.cat([output['localization_logits'],output['damage_logits']],1)[0].cpu().numpy()))
        logits=torch.from_numpy(reconstruct_parent(tiles,parent['width'],parent['height']))
        loc=logits[0].sigmoid().numpy(); severity=logits[1:].softmax(0).numpy()
        _, masks=ds._parent(pid); valid=masks['joint_valid'].astype(bool)
        fb,fc,fl=fuse(boxes,conf,cls,loc,severity,valid)
        torch.cuda.synchronize(); fusion_seconds=time.perf_counter()-start
        # Ground truth is accessed only after both predictions are finalized.
        lines=(data/'labels/val'/(pid+'.txt')).read_text().splitlines()
        labels=np.array([[float(v) for v in line.split()] for line in lines],dtype=np.float32).reshape(-1,5)
        gt_cls=labels[:,0].astype(int); xy=labels[:,1:3]*[parent['width'],parent['height']]; wh=labels[:,3:5]*[parent['width'],parent['height']]
        gt_boxes=np.concatenate([xy-wh/2,xy+wh/2],1)
        for name,b,c,l in [('yolo_only',boxes,conf,cls),('fused',fb,fc,fl)]:
            stats[name].append(dict(tp=matches(b,l,gt_boxes,gt_cls),conf=c,cls=l,truth=gt_cls))
        report['latencies'].append(dict(parent_id=pid,detector_seconds=detector_seconds,unet_and_fusion_seconds=fusion_seconds))
        report['predictions'].append(dict(parent_id=pid,yolo_boxes=boxes.tolist(),yolo_scores=conf.tolist(),yolo_classes=cls.tolist(),
            fused_boxes=fb.tolist(),fused_scores=fc.tolist(),fused_classes=fl.tolist()))
        if pid in samples:
            folder=OUT/pid; folder.mkdir()
            img=Image.open(source).convert('RGB')
            for name,b,c,l in [('yolo',boxes,conf,cls),('fused',fb,fc,fl)]:
                canvas=img.copy(); draw=ImageDraw.Draw(canvas)
                for box,score,label in zip(b,c,l):
                    if score>=.25: draw.rectangle(tuple(box),outline=tuple(COLORS[label+1]),width=2)
                canvas.save(folder/(name+'.png'))
            damage=np.zeros(valid.shape,np.uint8)
            for box,score,label in reversed(list(zip(fb,fc,fl))):
                if score<.25:continue
                x0,y0=np.maximum(0,np.floor(box[:2]).astype(int)); x1,y1=np.minimum([parent['width'],parent['height']],np.ceil(box[2:]).astype(int))
                region=damage[y0:y1,x0:x1]; region[loc[y0:y1,x0:x1]>=.5]=label+1
            damage[~valid]=255
            export_map(source_path(ds.raw,parent['images_post']),folder/'fused_map.tif',damage)
        report['images_completed']=n+1
        if (n+1)%10==0: save(); print('Fusion evaluated',n+1,'/100',flush=True)
    report['metrics']={name:summarize(rows) for name,rows in stats.items()}
    report['status']='complete'; save()
    print(json.dumps(report['metrics'],indent=2),flush=True)

if __name__=='__main__':main()
