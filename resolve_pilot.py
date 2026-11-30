"""Conservative overlap masks and classical alignment diagnostics; no ML or warping."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from shapely import intersects_xy

from xbdprep.core import load_features, read_rgb, read_json, sha256, write_json, new_output


def conservative_masks(features, width, height):
    """Keep the building union; ignore ALL ambiguous ownership pixels for damage.

    Instance 0 means either background or ambiguity: consult instance_valid.
    Pixel outputs are independent of polygon ordering apart from local instance IDs.
    """
    coverage = np.zeros((height, width), np.uint32)
    classes = np.zeros((height, width), np.uint16)
    instances = np.zeros((height, width), np.uint32)
    damage = np.zeros((height, width), np.uint8)
    mapping = []
    for index, (uid, geom, label) in enumerate(features, 1):
        x0, y0, x1, y1 = geom.bounds
        x0, y0 = max(0, int(np.floor(x0))), max(0, int(np.floor(y0)))
        x1, y1 = min(width, int(np.ceil(x1))), min(height, int(np.ceil(y1)))
        xx, yy = np.meshgrid(np.arange(x0, x1) + .5, np.arange(y0, y1) + .5)
        inside = intersects_xy(geom, xx, yy)
        if not inside.any():
            raise ValueError(f"Subpixel building needs policy review: {uid}")
        coverage[y0:y1, x0:x1][inside] += 1
        classes[y0:y1, x0:x1][inside] |= 1 << (5 if label == 255 else label)
        instances[y0:y1, x0:x1][inside] = index
        damage[y0:y1, x0:x1][inside] = label
        mapping.append({'instance_id': index, 'uid': uid, 'label': label, 'covered_pixels': int(inside.sum())})
    overlap = coverage > 1
    conflict = overlap & ((classes & (classes - np.minimum(classes, 1))) != 0)
    damage[overlap] = 255
    instances[overlap] = 0
    building = (coverage > 0).astype(np.uint8)
    instance_valid = (~overlap).astype(np.uint8)
    damage_valid = (damage != 255).astype(np.uint8)
    stats = {'building_pixels': int(building.sum()), 'overlap_pixels': int(overlap.sum()),
             'different_label_overlap_pixels': int(conflict.sum()),
             'damage_ignored_pixels': int((damage == 255).sum())}
    return {'building': building, 'damage': damage, 'instances': instances,
            'instance_valid': instance_valid, 'damage_valid': damage_valid,
            'overlap': overlap.astype(np.uint8)}, mapping, stats


def alignment(pre, post):
    """Diagnostic affine fit of ORB matches. Not a validated registration transform."""
    cv2.setRNGSeed(2026)
    cv2.setNumThreads(1)
    orb = cv2.ORB_create(nfeatures=3000)
    kp1, d1 = orb.detectAndCompute(cv2.cvtColor(pre, cv2.COLOR_RGB2GRAY), None)
    kp2, d2 = orb.detectAndCompute(cv2.cvtColor(post, cv2.COLOR_RGB2GRAY), None)
    if d1 is None or d2 is None:
        return {'status': 'insufficient_features'}
    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
    good = [m for group in matches if len(group) == 2 for m, n in [group] if m.distance < .75*n.distance]
    # A target descriptor can be selected by multiple source points; retain best only.
    unique = {}
    for m in sorted(good, key=lambda m:m.distance):
        unique.setdefault(m.trainIdx, m)
    good = list(unique.values())
    if len(good) < 20:
        return {'status': 'insufficient_matches', 'matches': len(good)}
    source = np.float32([kp1[m.queryIdx].pt for m in good])
    target = np.float32([kp2[m.trainIdx].pt for m in good])
    matrix, mask = cv2.estimateAffine2D(source, target, method=cv2.RANSAC,
                                      ransacReprojThreshold=3, maxIters=3000, confidence=.99)
    if matrix is None or mask is None or int(mask.sum()) < 15:
        return {'status': 'unstable_fit', 'matches': len(good)}
    keep = mask.ravel().astype(bool)
    predicted = source @ matrix[:, :2].T + matrix[:, 2]
    residual = np.linalg.norm(predicted-target, axis=1)[keep]
    displacement = np.linalg.norm(target-source, axis=1)[keep]
    bounds = np.ptp(source[keep], axis=0)
    return {'status': 'diagnostic_only', 'matches': len(good), 'inliers': int(keep.sum()),
            'inlier_fraction': float(keep.mean()), 'affine_pre_to_post': matrix.tolist(),
            'median_inlier_displacement_px': float(np.median(displacement)),
            'median_fit_residual_px': float(np.median(residual)),
            'inlier_extent_fraction_xy': (bounds / [pre.shape[1], pre.shape[0]]).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=Path, default=Path('data/raw/xbd_pilot_v1'))
    parser.add_argument('--out', type=Path, default=Path('outputs/pilot_resolved_v1'))
    args = parser.parse_args()
    root = args.pilot.resolve()
    log = read_json(root/'extraction.json')
    if log['status'] != 'complete':
        raise ValueError('Incomplete extraction')
    for item in log['extracted']:
        path = (root/item['path']).resolve()
        if root not in path.parents or sha256(path) != item['sha256']:
            raise ValueError('Source changed since extraction')
    out = new_output(args.out, root)
    rows, diagnostics, mappings = [], {}, {}
    for pair in log['pairs']:
        if Path(pair).name != pair or any(c in pair for c in '/\\:'):
            raise ValueError('Unsafe pair ID')
        dest = out/pair
        dest.mkdir()
        images = {}
        for time in ('pre', 'post'):
            stem = f'{pair}_{time}_disaster'
            image = read_rgb(root/f'geotiffs/tier1/images/{stem}.tif')
            images[time] = image
            metadata, features = load_features(root/f'geotiffs/tier1/labels/{stem}.json',1024,1024,
                                               post=time == 'post',boundary_tolerance=.1)
            masks, ids, stats = conservative_masks(features,1024,1024)
            mappings[f'{pair}/{time}'] = ids
            for name, array in masks.items():
                if name == 'instances':
                    np.save(dest/f'{time}_{name}.npy',array,allow_pickle=False)
                else:
                    Image.fromarray(array).save(dest/f'{time}_{name}.png')
            rows.append({'pair':pair,'time':time,**stats})
            if stats['overlap_pixels']:
                yy,xx = np.where(masks['overlap'])
                x0,x1=max(0,int(xx.min())-40),min(1024,int(xx.max())+41)
                y0,y1=max(0,int(yy.min())-40),min(1024,int(yy.max())+41)
                overlay=image.copy(); overlay[masks['overlap'].astype(bool)]=[255,0,255]
                a=Image.fromarray(image[y0:y1,x0:x1]); b=Image.fromarray(overlay[y0:y1,x0:x1])
                sheet=Image.new('RGB',(a.width*2,a.height+30),'white')
                sheet.paste(a,(0,30));sheet.paste(b,(a.width,30))
                ImageDraw.Draw(sheet).text((5,5),'LEFT original | RIGHT ambiguous pixels in magenta',fill='black')
                sheet.save(dest/f'{time}_overlap_review.png')
        diagnostics[pair]=alignment(images['pre'],images['post'])
        print(f'Processed {pair}',flush=True)
    with (out/'overlap_counts.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    write_json(out/'instances.json',mappings)
    write_json(out/'alignment_diagnostics.json',diagnostics)
    write_json(out/'run.json',{'status':'complete','pairs':len(log['pairs']),
        'script_sha256':sha256(__file__),'opencv':cv2.__version__,
        'source_log_sha256':sha256(root/'extraction.json'),
        'overlap_policy':'building union retained; all overlap pixels damage=255, instance=0, instance_valid=0',
        'alignment_policy':'diagnostic only; no image or polygon warping',
        'training_approved':False})
    print(f'Complete: {out}')


if __name__ == '__main__':
    main()
