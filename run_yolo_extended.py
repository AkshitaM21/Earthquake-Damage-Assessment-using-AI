"""Bounded, twenty-epoch YOLO11n damage detection pilot; no target-test use."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parent
os.environ['YOLO_CONFIG_DIR'] = str(ROOT/'outputs/yolo_settings')
Path(os.environ['YOLO_CONFIG_DIR']).mkdir(parents=True, exist_ok=True)
os.environ['WANDB_MODE'] = 'disabled'
import json
import hashlib
import time

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1048576),b''): h.update(block)
    return h.hexdigest()

def main():
    os.chdir(ROOT)
    out=ROOT/'outputs/yolo_extended_v1'
    out.mkdir(exist_ok=False)
    report={'status':'verifying','test_images_loaded':0,'epochs_requested':20,
            'purpose':'Preliminary YOLO detector; not full pipeline validation'}
    def save():
        temp=out/'status.tmp'
        temp.write_text(json.dumps(report,indent=2),encoding='utf-8')
        temp.replace(out/'status.json')
    save()
    try:
        dataset=ROOT/'data/yolo_1000_v1'
        manifest=json.loads((dataset/'manifest.json').read_text())
        assert manifest['status']=='complete'
        records=manifest['images']
        assert sum(r['split']=='train' for r in records)==1000
        assert sum(r['split']=='validation' for r in records)==100
        groups={s:{r['geographic_group'] for r in records if r['split']==s} for s in ('train','validation')}
        assert not groups['train'] & groups['validation']
        for r in records:
            folder='train' if r['split']=='train' else 'val'
            for kind,ext,key in [('images','.png','image_sha256'),('labels','.txt','label_sha256')]:
                assert digest(dataset/kind/folder/(r['parent_id']+ext))==r[key]
        import torch
        import ultralytics
        from ultralytics import YOLO, settings
        settings.update({k:False for k in ('sync','wandb','comet','mlflow','clearml','neptune') if k in settings})
        assert torch.cuda.is_available(), 'CUDA required for this bounded pilot'
        torch.set_num_threads(2)
        report.update(status='loading_pretrained',manifest_sha256=digest(dataset/'manifest.json'),
                      torch=torch.__version__,ultralytics=ultralytics.__version__,gpu=torch.cuda.get_device_name(0))
        save()
        model=YOLO(str(ROOT/'yolo11n.pt'))
        report['initial_weights_sha256']=digest(ROOT/'yolo11n.pt')
        report['initial_weights_source']='https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt'
        started=time.time()
        def epoch_end(trainer):
            report.update(status='training',epochs_completed=min(trainer.epoch+1,20),elapsed_seconds=time.time()-started)
            save()
        model.add_callback('on_fit_epoch_end',epoch_end)
        report['status']='training'; save()
        model.train(data=str(dataset/'data.yaml'),epochs=20,imgsz=640,batch=2,device=0,
                    workers=0,cache=False,seed=2026,deterministic=True,amp=True,
                    project=str(out),name='train',exist_ok=False,pretrained=True,
                    optimizer='AdamW',lr0=0.001,warmup_epochs=1,patience=20,
                    mosaic=0.0,mixup=0.0,close_mosaic=0,plots=True,max_det=1000,
                    save=True,verbose=False)
        best=out/'train/weights/best.pt'
        report.update(status='validating',checkpoint_sha256=digest(best)); save()
        metrics=YOLO(str(best)).val(data=str(dataset/'data.yaml'),split='val',imgsz=640,
                                  batch=2,device=0,workers=0,max_det=1000,plots=True,
                                  project=str(out),name='validation',exist_ok=False)
        measured={k:float(v) for k,v in metrics.results_dict.items()}
        report.update(status='complete',elapsed_seconds=time.time()-started,validation_metrics=measured)
        save()
        print(json.dumps(report,indent=2),flush=True)
    except Exception as exc:
        report.update(status='failed',error=repr(exc)); save(); raise

if __name__=='__main__': main()
