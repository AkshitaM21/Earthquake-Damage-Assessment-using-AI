"""Create display-only GeoTIFF annotation review sheets; never repair targets."""
import argparse
import csv
import html
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from shapely import from_wkt
import tifffile

from xbdprep.core import sha256

COLORS = {"no-damage": "lime", "minor-damage": "yellow", "major-damage": "orange",
          "destroyed": "red", "un-classified": "magenta"}


def image_and_outlines(image_path, label_path, post):
    array = tifffile.imread(image_path)
    if array.shape != (1024, 1024, 3) or array.min() < 0 or array.max() > 255:
        raise ValueError("Unexpected image shape/range; do not guess a display conversion")
    # A display copy only; range check makes this conversion lossless for this pilot.
    image = Image.fromarray(array.astype(np.uint8))
    overlay = image.copy()
    draw = ImageDraw.Draw(overlay)
    document = json.loads(label_path.read_text(encoding="utf-8"))
    issues = []
    for feature in document["features"]["xy"]:
        uid = feature["properties"]["uid"]
        geometry = from_wkt(feature["wkt"])
        if geometry.is_empty or geometry.geom_type not in {"Polygon", "MultiPolygon"}:
            issues.append({"uid": uid, "issue": "empty_or_nonpolygon"})
            continue
        bounds = geometry.bounds
        if not geometry.is_valid:
            issues.append({"uid": uid, "issue": "invalid_geometry", "bounds": list(bounds)})
        if bounds[0] < 0 or bounds[1] < 0 or bounds[2] > 1024 or bounds[3] > 1024:
            issues.append({"uid": uid, "issue": "outside_image_bounds", "bounds": list(bounds)})
        color = COLORS.get(feature["properties"].get("subtype"), "magenta") if post else "cyan"
        polygons = [geometry] if geometry.geom_type == "Polygon" else geometry.geoms
        for polygon in polygons:
            for ring in [polygon.exterior, *polygon.interiors]:
                # Pillow limits drawing to the canvas. Original geometry is not changed.
                coords = [(float(x), float(y)) for x, y, *_ in ring.coords]
                draw.line(coords, fill=color, width=2)
    return image, overlay, issues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=Path("data/raw/xbd_pilot_v1"))
    parser.add_argument("--out", type=Path, default=Path("outputs/visual_review_v1"))
    args = parser.parse_args()
    root, out = args.pilot.resolve(), args.out.resolve()
    if out == root or root in out.parents:
        parser.error("Output must be outside the original pilot")
    log = json.loads((root / "extraction.json").read_text())
    if log["status"] != "complete":
        parser.error("Extraction must be complete")
    for rec in log["extracted"]:
        source = (root / rec["path"]).resolve()
        if root not in source.parents or sha256(source) != rec["sha256"]:
            parser.error(f"Source changed or invalid: {rec['path']}")
    out.mkdir(parents=True, exist_ok=False)
    rows, all_issues, cards = [], [], []
    for pair in log["pairs"]:
        if Path(pair).name != pair or any(c in pair for c in "\\/:"):
            raise ValueError("Unsafe pair ID")
        panels, problems = [], []
        for time in ("pre", "post"):
            image = root / f"geotiffs/tier1/images/{pair}_{time}_disaster.tif"
            label = root / f"geotiffs/tier1/labels/{pair}_{time}_disaster.json"
            original, overlay, issues = image_and_outlines(image, label, time == "post")
            panels.append((original, overlay))
            problems.extend({"pair": pair, "time": time, **issue} for issue in issues)
        sheet = Image.new("RGB", (2048, 2140), "#ffffff")
        for x, (original, overlay) in zip((0, 1024), panels):
            sheet.paste(original, (x, 50))
            sheet.paste(overlay, (x, 1074))
        draw = ImageDraw.Draw(sheet)
        draw.text((12, 8), pair + " | LEFT: PRE-EVENT | RIGHT: POST-EVENT", fill="black")
        draw.text((12, 28), "TOP: imagery | BOTTOM: original annotation outlines | DISPLAY ONLY - NO MODEL", fill="black")
        draw.text((12, 2105), "Pre: cyan | Post: green=no damage, yellow=minor, orange=major, red=destroyed, magenta=unknown", fill="black")
        sheet.save(out / f"{pair}.png")
        rows.append({"pair_id": pair, "flagged_objects": len(problems), "alignment": "",
                     "visibility": "", "annotation_review": "", "notes": "", "reviewer": ""})
        all_issues.extend(problems)
        escaped = html.escape(pair)
        cards.append(f'<article><h2>{escaped}</h2><p>Flagged objects: {len(problems)}</p>'
                     f'<a href="{escaped}.png"><img loading="lazy" src="{escaped}.png" alt="{escaped}"></a></article>')
    with (out / "review.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    (out / "geometry_flags.json").write_text(json.dumps(all_issues, indent=2), encoding="utf-8")
    (out / "index.html").write_text('<!doctype html><html><head><meta charset="utf-8"><title>xBD visual review</title>'
        '<style>body{font:16px sans-serif;margin:24px;background:#eee}article{background:white;padding:16px;margin-bottom:24px}'
        'img{max-width:100%;height:auto}h2{font-size:18px}</style></head><body><h1>Development pilot: human review</h1>'
        '<p>Original annotation outlines, not predictions. Click images to zoom. Record observations in review.csv. '
        'Colors reproduce dataset labels; they do not certify structural safety. Original data is unchanged.</p>'
        + ''.join(cards) + '</body></html>', encoding="utf-8")
    (out / "run.json").write_text(json.dumps({"status": "complete", "pairs": len(rows),
        "flagged_pairs": sum(r["flagged_objects"] > 0 for r in rows), "flagged_objects": len(all_issues),
        "source_extraction_log_sha256": sha256(root / "extraction.json"), "script_sha256": sha256(__file__),
        "numpy_version": np.__version__, "tifffile_version": tifffile.__version__,
        "display_conversion": "range-checked 0..255 to uint8, preserving three-channel order; no stretch",
        "scope": "Visual review artifacts only; no corrected annotations, segmentation targets or ML"}, indent=2), encoding="utf-8")
    print(f"Created {len(rows)} review sheets: {out}")
    print(f"Geometry flags: {len(all_issues)} objects in {sum(r['flagged_objects'] > 0 for r in rows)} pairs")


if __name__ == "__main__":
    main()
