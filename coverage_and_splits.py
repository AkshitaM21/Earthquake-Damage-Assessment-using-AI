"""Audit pilot coverage and propose event splits. No training or source edits."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re

import numpy as np
from PIL import Image
import tifffile
from xbdprep.core import read_csv, write_csv, write_json, sha256, source_path, new_output

VALIDATION_EVENTS = {'hurricane-florence', 'santa-rosa-wildfire'}
TARGET_EVENT = 'mexico-earthquake'


def coverage_masks(array, nodata):
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError('Expected HWC three-channel TIFF')
    finite = np.isfinite(array).all(axis=2)
    # Any channel containing declared no-data invalidates the RGB observation.
    valid = finite.copy()
    if nodata is not None:
        valid &= ~(np.isnan(array).any(axis=2) if np.isnan(nodata)
                   else (array == nodata).any(axis=2))
    black = (array == 0).all(axis=2)
    return valid, black


def assignment(partition, event):
    if event == TARGET_EVENT:
        return 'test'
    if partition != 'tier1':
        return 'unused'
    return 'validation' if event in VALIDATION_EVENTS else 'train'


def inventory_pairs(rows):
    pattern = re.compile(r'^geotiffs/(tier1|tier3|test|hold)/(images|labels)/(.+)_(pre|post)_disaster\.(tif|json)$')
    groups = defaultdict(dict)
    seen = set()
    for row in rows:
        match = pattern.fullmatch(row['path'])
        if not match or row['kind'] != 'file':
            continue
        partition, folder, pair, time, ext = match.groups()
        if (folder, ext) not in {('images', 'tif'), ('labels', 'json')}:
            continue
        if row['path'] in seen:
            raise ValueError('Duplicate archive path: ' + row['path'])
        seen.add(row['path'])
        groups[(partition, pair)][folder + '_' + time] = row
    result = []
    for (partition, pair), members in sorted(groups.items()):
        if set(members) != {'images_pre', 'images_post', 'labels_pre', 'labels_post'}:
            raise ValueError('Incomplete pair: ' + pair)
        event = pair.rsplit('_', 1)[0]
        result.append(dict(pair_id=pair, original_partition=partition, event_id=event,
                           proposed_split=assignment(partition, event),
                           bytes=sum(int(r['bytes']) for r in members.values()),
                           **{key: value['path'] for key, value in members.items()}))
    return result


def bounds(page):
    tags = page.tags
    if 34264 in tags or not all(k in tags for k in (33550, 33922, 34735)):
        return None
    keys = tags[34735].value
    lookup = {keys[i]: keys[i+3] for i in range(4, len(keys), 4) if keys[i+1] == 0}
    if lookup.get(2048) != 4326 or lookup.get(1025) != 1:
        return None
    sx, sy, _ = tags[33550].value
    tie = tags[33922].value
    if len(tie) != 6 or sx <= 0 or sy <= 0:
        return None
    i, j, _, x, y, _ = tie
    left, top = x-i*sx, y+j*sy
    return [left, top-page.imagelength*sy, left+page.imagewidth*sx, top]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, default=Path('data/raw/xbd_pilot_v1'))
    parser.add_argument('--audit', type=Path, default=Path('outputs/geotiff_audit_v1'))
    parser.add_argument('--inventory', type=Path, default=Path('outputs/archive_inventory_v1/inventory.csv'))
    parser.add_argument('--out', type=Path, default=Path('outputs/coverage_split_v1'))
    args = parser.parse_args()
    manifest = read_csv(args.audit/'manifest.csv')
    candidates = inventory_pairs(read_csv(args.inventory))
    out = new_output(args.out, args.raw)
    write_json(out/'run.json', {'status':'in_progress', 'training_approved':False})
    (out/'diagnostic_masks').mkdir()
    image_rows, pair_rows, footprints = [], [], []
    for row in manifest:
        pair = row['pair_id']
        masks = []
        for time in ('pre', 'post'):
            path = source_path(args.raw, row[time+'_image'])
            digest = sha256(path)
            if digest != row[time+'_image_sha256']:
                raise ValueError('Source changed since audit: ' + str(path))
            with tifffile.TiffFile(path) as f:
                page = f.pages[0]
                array = page.asarray()
                nodata_tag = page.tags.get(42113)
                nodata_text = str(nodata_tag.value).strip('\x00') if nodata_tag else None
                valid, black = coverage_masks(array, float(nodata_text) if nodata_text is not None else None)
                bbox = bounds(page)
            masks.append((valid, black))
            footprints.append({'pair_id':pair, 'time':time, 'bounds_wgs84':bbox})
            image_rows.append(dict(pair_id=pair, time=time, nodata_tag=nodata_text,
                pixels=int(valid.size), metadata_invalid_pixels=int((~valid).sum()),
                all_zero_pixels=int(black.sum()), all_zero_fraction=float(black.mean()),
                fully_zero_rows=int(black.all(axis=1).sum()), fully_zero_columns=int(black.all(axis=0).sum()),
                source_sha256=digest))
        if masks[0][0].shape != masks[1][0].shape:
            raise ValueError('Pair dimensions differ')
        paired_valid = masks[0][0] & masks[1][0]
        candidate = paired_valid & ~masks[0][1] & ~masks[1][1]
        # Diagnostic only: zero exclusion may also remove legitimate dark pixels.
        for label, mask in [('metadata_valid', paired_valid), ('nonzero_candidate', candidate)]:
            Image.fromarray(mask.astype('uint8')).save(out/'diagnostic_masks'/f'{pair}_{label}.png')
        pair_rows.append(dict(pair_id=pair, event_id=row['event_id'],
            proposed_split=assignment(row['original_split'],row['event_id']),
            paired_metadata_valid_fraction=float(paired_valid.mean()),
            paired_nonzero_candidate_fraction=float(candidate.mean()),
            coverage_status='review_zero_pixels' if any(m[1].any() for m in masks) else 'no_zero_pixels_detected',
            cloud_status='not_measured', training_approved=False))
    pilot_ids = {r['pair_id'] for r in manifest}
    for r in candidates:
        r['pilot_reviewed'] = r['pair_id'] in pilot_ids
        r['geographic_group'] = 'pending_full_geography_audit'
        r['assignment_status'] = 'provisional'
        if r['pilot_reviewed'] and r['proposed_split'] == 'test':
            raise ValueError('Reviewed pilot intersects target test')
    # Diagnostic overlap checks are limited to extracted pilot footprints.
    overlaps = []
    for i,a in enumerate(footprints):
        for b in footprints[i+1:]:
            if a['pair_id']==b['pair_id'] or a['bounds_wgs84'] is None or b['bounds_wgs84'] is None:
                continue
            x,y=a['bounds_wgs84'],b['bounds_wgs84']
            if min(x[2],y[2])>max(x[0],y[0]) and min(x[3],y[3])>max(x[1],y[1]):
                overlaps.append({'a':a['pair_id'], 'a_time':a['time'], 'b':b['pair_id'], 'b_time':b['time']})
    for name,rows in [('image_coverage',image_rows),('pair_coverage',pair_rows),('split_candidates',candidates)]:
        write_csv(out/(name+'.csv'),rows,list(rows[0]))
    write_json(out/'pilot_geography.json', {'footprints':footprints,'overlap_candidates':overlaps,
        'scope':'Pilot only; absent overlaps do not certify full-dataset independence'})
    counts = Counter(r['proposed_split'] for r in candidates)
    sizes = {s:sum(r['bytes'] for r in candidates if r['proposed_split']==s) for s in counts}
    summary = dict(status='complete', training_approved=False, split_frozen=False,
        pilot_pairs=len(manifest), images=len(image_rows), proposed_counts=dict(counts), proposed_bytes=sizes,
        images_with_zero_pixels=sum(r['all_zero_pixels']>0 for r in image_rows),
        metadata_invalid_pixels=sum(r['metadata_invalid_pixels'] for r in image_rows),
        pilot_overlap_candidates=len(overlaps),
        protocol='B: source-event training to entire held-out Mexico earthquake',
        validation_events=sorted(VALIDATION_EVENTS), target_event=TARGET_EVENT,
        exclusions_applied=0, ml_ran=False,
        source_hashes={'script':sha256(__file__), 'inventory':sha256(args.inventory),
                       'audit_manifest':sha256(args.audit/'manifest.csv')},
        limitations=['Full subset geography and duplicate checks pending',
                    'Cloud/visibility coverage not measured', 'Zero pixels are suspects, not certified no-data',
                    'Class support audit pending for selected full subset'])
    write_json(out/'run.json',summary)
    print(summary)


if __name__ == '__main__':
    main()
