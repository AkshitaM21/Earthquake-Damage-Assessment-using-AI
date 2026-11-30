"""Inference-only validation demo. No fitting, target-test reads or label gating."""
import argparse
import html
import json
import time
from pathlib import Path

import numpy as np
import torch
import tifffile
from PIL import Image
from xbddata import PatchDataset, reconstruct_parent
from xbdmodel import build_model
from xbdprep.core import sha256, source_path

COLORS = np.array([[0, 0, 0], [46, 160, 90], [255, 210, 40],
                   [245, 125, 35], [210, 45, 60]], dtype=np.uint8)
GEO_TAGS = (33550, 33922, 34264, 34735, 34736, 34737)


def export_map(source, target, labels):
    """Copy source spatial tags without resampling; verify lossless labels/tags."""
    with tifffile.TiffFile(source) as src:
        tags = [(t.code, t.dtype, t.count, t.value, False)
                for t in src.pages[0].tags.values() if t.code in GEO_TAGS]
    tifffile.imwrite(target, labels, photometric='minisblack', metadata=None,
                     extratags=tags + [(42113, 's', 0, '255', False)])
    with tifffile.TiffFile(target) as dst:
        assert np.array_equal(dst.asarray(), labels)
        for code, _, _, value, _ in tags:
            assert dst.pages[0].tags[code].value == value
    return bool(tags)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default='outputs/dataflow_demo_v1')
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = Path('outputs/train_paired_pilot_v1/best.pt')
    config = json.loads(Path('outputs/train_paired_pilot_v1/resolved.json').read_text())['config']
    dataset = PatchDataset(config['index_root'], 'validation', mode='paired')
    parents = sorted({r['parent_id'] for r in dataset.rows})
    selected = sorted(np.random.default_rng(2026).choice(parents, 2, replace=False).tolist())
    report = dict(status='running', split='validation', seed=2026,
                  selection='two parents sampled before inference without inspecting labels',
                  checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint),
                  source_sha256=sha256(__file__), device=str(device),
                  threshold=0.5, trained_this_run=False, test_images_loaded=0,
                  warning='Unvalidated demonstration; pilot damage classification failed. Not for response decisions.',
                  classes={'0':'background','1':'no damage','2':'minor','3':'major','4':'destroyed','255':'no coverage'},
                  parents=[])
    def save():
        (out/'run.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    save()
    model = build_model(config).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True)['model'])
    model.eval()
    cards = []
    for parent_id in selected:
        started = time.perf_counter()
        parent = dataset.parents[parent_id]
        tiles = []
        with torch.inference_mode():
            for index, row in enumerate(dataset.rows):
                if row['parent_id'] != parent_id:
                    continue
                sample = dataset[index]
                # Only imagery enters the model. No annotations gate predictions.
                tensor = torch.from_numpy(sample['image'][None]).to(device)
                outputs = model(tensor)
                logits = torch.cat([outputs['localization_logits'], outputs['damage_logits']], dim=1)
                tiles.append((row, logits[0].cpu().numpy()))
        stitched = reconstruct_parent(tiles, parent['width'], parent['height'])
        if not np.isfinite(stitched).all():
            raise ValueError('Nonfinite predictions')
        probability = torch.from_numpy(stitched[0]).sigmoid().numpy()
        prediction = np.where(probability >= 0.5, stitched[1:].argmax(0)+1, 0).astype(np.uint8)
        images, masks = dataset._parent(parent_id)
        valid = masks['joint_valid'].astype(bool)
        prediction[~valid] = 255
        folder = out/parent_id
        folder.mkdir()
        Image.fromarray(prediction).save(folder/'prediction_labels.png')
        geo = export_map(source_path(dataset.raw, parent['images_post']), folder/'prediction.tif', prediction)
        np.savez_compressed(folder/'prediction.npz', labels=prediction,
                            localization_probability=probability, joint_valid=valid)
        truth = masks['post_damage'].copy()
        truth[~(masks['post_damage_valid'].astype(bool) & valid)] = 255
        for name, array in [('pre', images['pre']), ('post', images['post'])]:
            Image.fromarray(np.moveaxis(array, 0, -1)).save(folder/(name+'.png'))
        post = np.moveaxis(images['post'], 0, -1)
        for name, labels in [('prediction', prediction), ('reference', truth)]:
            overlay = post.copy()
            foreground = (labels >= 1) & (labels <= 4)
            overlay[foreground] = (0.45*post[foreground]+0.55*COLORS[labels[foreground]]).astype(np.uint8)
            overlay[labels == 255] = (105, 105, 105)
            Image.fromarray(overlay).save(folder/(name+'_overlay.png'))
        counts = {str(k):int((prediction == k).sum()) for k in (0,1,2,3,4,255)}
        report['parents'].append(dict(parent_id=parent_id, patch_count=len(tiles),
            predicted_pixel_counts=counts, seconds=time.perf_counter()-started,
            source_post=parent['images_post'], source_sha256=parent['post_image_sha256'],
            spatial_tags_copied=geo, prediction_sha256=sha256(folder/'prediction.tif')))
        panels = ''.join(f'<figure><img src="{html.escape(parent_id)}/{file}"><figcaption>{caption}</figcaption></figure>'
                         for file, caption in [('pre.png','Pre-event image'),('post.png','Post-event image'),
                         ('prediction_overlay.png','MODEL prediction — not ground truth'),
                         ('reference_overlay.png','REFERENCE annotation — review only')])
        cards.append(f'<section><h2>{html.escape(parent_id)}</h2><div class="grid">{panels}</div>'
                     f'<p><a href="{parent_id}/prediction.tif">Download spatial label TIFF</a> · '
                     f'<a href="{parent_id}/prediction.npz">Prediction arrays</a></p></section>')
        save()
        print('Completed', parent_id, flush=True)
    (out/'index.html').write_text('''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Satellite damage data flow demonstration</title>
<style>body{font:17px system-ui;max-width:1250px;margin:32px auto;padding:0 20px;background:#f5f6f8;color:#182230}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}figure{margin:0}img{width:100%;display:block}figcaption{padding:8px 0;font-weight:600}
section{background:white;padding:22px;margin:24px 0}h2{overflow-wrap:anywhere;font-size:20px}a{color:#125b9e}@media(max-width:650px){.grid{grid-template-columns:1fr}}</style>
<h1>Satellite damage data flow demonstration</h1>
<p>Pre/post imagery → 256-pixel tiles → paired U-Net → full-image predictions → spatial TIFF and review overlays.</p>
<p><strong>Research demonstration only.</strong> Existing one-epoch checkpoint; no new training. Pilot validation failed to recover damaged classes. These maps are not reliable damage assessments. YOLO and model fusion are not implemented.</p>
<p>Two validation parents selected with seed 2026 before inference. No earthquake test images opened. Reference annotations are displayed separately and never used to gate predictions.</p>
<p>Colors: green = no damage; yellow = minor; orange = major; red = destroyed; grey = ignored/no coverage. Background retains the source image. Counts in <a href="run.json">run.json</a> describe pixels, not buildings.</p>'''+''.join(cards)+'</html>', encoding='utf-8')
    report['status'] = 'complete'
    save()
    print('Data flow demonstration complete:', out/'index.html')


if __name__ == '__main__':
    main()
