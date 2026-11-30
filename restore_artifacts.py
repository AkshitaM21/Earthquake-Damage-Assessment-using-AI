"""Restore published model/report paths expected by original local scripts."""
import json,shutil
from pathlib import Path
from prepare_repository import sha
ROOT=Path(__file__).resolve().parent
def copy(src,dst):
    if dst.exists():
        if sha(src)!=sha(dst):raise ValueError('Refusing to overwrite different file: '+str(dst))
        return
    dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
def main():
    for item in json.loads((ROOT/'models/manifest.json').read_text()):
        src=ROOT/item['path']
        assert sha(src)==item['sha256']
        copy(src,ROOT/item['source'])
    runs={'unet_post':'train_post_pilot_v1','unet_paired':'train_paired_pilot_v1','yolo_pilot':'yolo_pilot_v3','yolo_extended':'yolo_extended_v1'}
    for name,run in runs.items():
        for src in (ROOT/'reports'/name).iterdir():
            rel=Path('train')/src.name if src.name in ('args.yaml','results.csv') else Path(src.name)
            copy(src,ROOT/'outputs'/run/rel)
    print('Published model/report paths restored. Dataset paths still require local setup.')
if __name__=='__main__':main()
