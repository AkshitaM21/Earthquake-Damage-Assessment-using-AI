"""Package existing artifacts for publication without satellite imagery."""
from pathlib import Path
import hashlib,json,shutil
ROOT=Path(__file__).resolve().parent
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()
def main():
    records=[]
    runs={'unet_post':'train_post_pilot_v1','unet_paired':'train_paired_pilot_v1','yolo_pilot':'yolo_pilot_v3','yolo_extended':'yolo_extended_v1'}
    for name,run in runs.items():
        folder=ROOT/'models'/name;folder.mkdir(parents=True,exist_ok=True)
        base=ROOT/'outputs'/run
        for kind in ('best','last'):
            src=base/(f'train/weights/{kind}.pt' if name.startswith('yolo') else f'{kind}.pt')
            dst=folder/src.name
            if dst.exists() and sha(dst)!=sha(src):raise ValueError('Different existing model: '+str(dst))
            if not dst.exists():shutil.copy2(src,dst)
            assert sha(src)==sha(dst)
            records.append(dict(path=dst.relative_to(ROOT).as_posix(),source=src.relative_to(ROOT).as_posix(),bytes=dst.stat().st_size,sha256=sha(dst),run=run,
                continuation='Fine-tune with new optimizer; final Ultralytics checkpoints are stripped' if name.startswith('yolo') else 'Model, optimizer, scaler and epoch included; trainer enforces exact provenance'))
        report=ROOT/'reports'/name;report.mkdir(parents=True,exist_ok=True)
        names=['status.json','resolved.json','epoch_001.json'] if name.startswith('unet') else ['status.json','train/args.yaml','train/results.csv']
        for rel in names:
            src=base/rel
            if src.exists():shutil.copy2(src,report/src.name)
        if name.startswith('unet'):
            mode='paired' if name.endswith('paired') else 'post'
            shutil.copy2(ROOT/f'configs/model_{mode}_v1.json',folder/'config.json')
    (ROOT/'models/manifest.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
    fusion=json.loads((ROOT/'outputs/fusion_evaluation_v1/report.json').read_text())
    keys=('status','test_images_loaded','images_completed','rule','limitations','metrics','yolo_sha256','unet_sha256','code_sha256')
    (ROOT/'reports/fusion_summary.json').write_text(json.dumps({k:fusion[k] for k in keys},indent=2),encoding='utf-8')
    manuscripts=ROOT/'manuscripts';manuscripts.mkdir(exist_ok=True)
    shutil.copy2(ROOT/'outputs/final_manuscript_v1/Mitra_NITCon2027_Final_Manuscript.docx',manuscripts/'Mitra_NITCon2027_Final_Manuscript.docx')
    print(f'Packaged {len(records)} checkpoints; {sum(r["bytes"] for r in records)/2**20:.1f} MiB logical size')
if __name__=='__main__':main()
