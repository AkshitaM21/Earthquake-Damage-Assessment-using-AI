"""Explain every flagged polygon in quarantined pairs without repairing data."""
from pathlib import Path
import numpy as np
from shapely import from_wkt, is_valid_reason
from xbdprep.core import read_csv, read_json, write_json, CLASSES, UNKNOWN


def main():
    root=Path('data/processed/xbd_v1'); raw=Path('data/raw/xbd_selected_v1')
    issues=[]
    for row in read_csv(root/'manifest.csv'):
        if row['status']=='ready': continue
        for time in ('pre','post'):
            data=read_json(raw/row['labels_'+time]); seen=set()
            width,height=data['metadata']['width'],data['metadata']['height']
            for feature in data['features']['xy']:
                props=feature.get('properties',{}); uid=props.get('uid')
                reasons=[]; overrun=None
                if not isinstance(uid,str) or not uid or uid in seen: reasons.append('missing_or_repeated_uid')
                seen.add(uid)
                try:
                    geom=from_wkt(feature['wkt'])
                    if geom.geom_type not in ('Polygon','MultiPolygon'): reasons.append('unsupported_geometry')
                    if geom.is_empty or geom.area<=0 or not geom.is_valid: reasons.append(str(is_valid_reason(geom)))
                    if not np.isfinite(geom.bounds).all(): reasons.append('nonfinite_bounds')
                    elif not geom.is_empty:
                        x0,y0,x1,y1=geom.bounds
                        overrun=max(0,-x0,-y0,x1-width,y1-height)
                        if overrun>.1: reasons.append('outside_bounds_above_0.1px')
                except Exception as exc:
                    reasons.append(type(exc).__name__+': '+str(exc))
                if time=='post' and props.get('subtype') not in CLASSES and props.get('subtype') not in UNKNOWN:
                    reasons.append('unsupported_subtype')
                if reasons:
                    issues.append(dict(pair_id=row['pair_id'],original_partition=row['original_partition'],
                        split=row['split'],time=time,uid=uid,reasons=reasons,overrun_pixels=overrun))
    write_json(root/'quarantine_issues.json',{
        'scope':'All features in both annotation files of all quarantined pairs; no repair applied','issues':issues})
    print(f'{len(issues)} problematic objects in {len({x["pair_id"] for x in issues})} pairs')


if __name__=='__main__': main()
