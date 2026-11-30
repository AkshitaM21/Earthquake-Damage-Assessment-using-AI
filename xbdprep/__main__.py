"""Explicit CLI: audit -> select -> render. No ML code is imported."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import re
import sys

import numpy as np
from PIL import Image, ImageDraw

from . import __version__
from .core import (CLASSES, image_info, read_rgb, load_features, new_output, rasterize,
                   read_csv, read_json, sha256, source_path, write_csv, write_json)

PATTERN = re.compile(r"^(?P<pair>.+)_(?P<time>pre|post)_disaster\.(?P<ext>png|tif|tiff|json)$", re.I)
SLOTS = ("pre_image", "post_image", "pre_label", "post_label")
FIELDS = ["record_id", "pair_id", "event_id", "collection", "original_split", "status",
          "width", "height", *SLOTS, *[s + "_sha256" for s in SLOTS],
          "pre_decoded_sha256", "post_decoded_sha256", "n_pre_buildings", "n_post_buildings",
          "n_no_damage", "n_minor_damage", "n_major_damage", "n_destroyed", "n_unknown",
          "flags"]


def provenance(command, **extra):
    return {"command": command, "created_utc": datetime.now(timezone.utc).isoformat(),
            "tool_version": __version__, "python": sys.version,
            "source_sha256": {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
            "dependencies": {n: importlib.metadata.version(n) for n in ("numpy", "Pillow", "shapely", "tifffile")},
            **extra}


def audit(args):
    root = args.raw.resolve()
    if not root.is_dir():
        raise ValueError(f"Dataset directory does not exist: {root}")
    groups, ignored = defaultdict(lambda: defaultdict(list)), []
    # Discover both labels and images so orphan labels are not lost.
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        match = PATTERN.match(path.name)
        if not match:
            if path.suffix.lower() in {".png", ".tif", ".tiff", ".json"}:
                ignored.append(path.relative_to(root).as_posix())
            continue
        kind = "label" if match["ext"].lower() == "json" else "image"
        expected = "images" if kind == "image" else "labels"
        if path.parent.name.lower() != expected:
            ignored.append(path.relative_to(root).as_posix())
            continue
        collection = path.parent.parent.relative_to(root).as_posix()
        groups[(collection, match["pair"])][f"{match['time'].lower()}_{kind}"].append(path)
    if not groups:
        raise ValueError("No xBD pairs found. Expected .../images/*_pre_disaster.png and .../labels/*.json")
    out = new_output(args.out, root)
    rows, issues, metadata, boundary_records = [], [], {}, []
    tolerance = getattr(args, "boundary_tolerance", 0.0)
    fingerprints = defaultdict(list)
    for number, ((collection, pair), files) in enumerate(sorted(groups.items()), 1):
        record = hashlib.sha256(f"{collection}/{pair}".encode()).hexdigest()[:20]
        row = dict.fromkeys(FIELDS, "")
        split_parts = [x.lower() for x in (root / collection).parts]
        splits = [x for x in split_parts if x in {"train", "tier1", "test", "hold", "holdout", "tier3", "val", "validation"}]
        row.update(record_id=record, pair_id=pair, event_id=pair.rsplit("_", 1)[0],
                   collection=collection, original_split=splits[-1] if splits else "unknown")
        flags, failed = [], False
        for slot in SLOTS:
            candidates = files.get(slot, [])
            if len(candidates) != 1:
                flags.append(f"{slot}:expected_one_found_{len(candidates)}")
                failed = True
            else:
                row[slot] = candidates[0].relative_to(root).as_posix()
                try:
                    row[slot + "_sha256"] = sha256(candidates[0])
                except OSError as exc:
                    flags.append(f"{slot}:{exc}")
                    failed = True
        if not failed:
            try:
                pre = image_info(source_path(root, row["pre_image"]))
                post = image_info(source_path(root, row["post_image"]))
                row.update(width=pre[0], height=pre[1], pre_decoded_sha256=pre[2], post_decoded_sha256=post[2])
                if pre[:2] != post[:2]:
                    raise ValueError("Pre/post image dimensions differ")
                pre_bounds, post_bounds = [], []
                pm, pf = load_features(source_path(root, row["pre_label"]), *pre[:2], post=False,
                                       boundary_tolerance=tolerance, boundary_log=pre_bounds)
                qm, qf = load_features(source_path(root, row["post_label"]), *post[:2], post=True,
                                       boundary_tolerance=tolerance, boundary_log=post_bounds)
                for time, entries in (("pre", pre_bounds), ("post", post_bounds)):
                    boundary_records.extend({"record_id": record, "time": time, **entry} for entry in entries)
                if pre_bounds or post_bounds:
                    flags.append("subpixel_boundary_overrun_retained_no_geometry_edit")
                metadata[record] = {"pre": pm, "post": qm}
                counts = Counter(label for _, _, label in qf)
                row.update(n_pre_buildings=len(pf), n_post_buildings=len(qf),
                           n_no_damage=counts[1], n_minor_damage=counts[2],
                           n_major_damage=counts[3], n_destroyed=counts[4], n_unknown=counts[255])
                if counts[255]:
                    flags.append("unknown_damage_present")
                if {x[0] for x in pf} != {x[0] for x in qf}:
                    flags.append("pre_post_uid_sets_differ_review")
                if pre[:2] != (1024, 1024):
                    flags.append("nonstandard_dimensions")
                for time, info in (("pre", pre), ("post", post)):
                    fingerprints[("file", row[time + "_image_sha256"])].append((record, time))
                    fingerprints[("decoded", info[2])].append((record, time))
            except (ValueError, KeyError, TypeError, OSError) as exc:
                flags.append(f"validation_error:{exc}")
                failed = True
            except Exception as exc:
                # GEOS and decoder-specific errors are logged per record, not hidden.
                flags.append(f"{type(exc).__name__}:{exc}")
                failed = True
        row["status"] = "blocked" if failed else "needs_visual_review"
        row["flags"] = " | ".join(flags)
        rows.append(row)
        for flag in flags:
            issues.append({"record_id": record, "issue": flag})
        if number % 100 == 0:
            print(f"Audited {number}/{len(groups)} pairs", flush=True)
    duplicate_rows = []
    for (kind, digest), members in sorted(fingerprints.items()):
        if len(members) > 1:
            for record, time in members:
                duplicate_rows.append({"kind": kind, "sha256": digest, "record_id": record, "time": time})
    write_csv(out / "manifest.csv", rows, FIELDS)
    write_csv(out / "issues.csv", issues, ["record_id", "issue"])
    write_csv(out / "duplicates.csv", duplicate_rows, ["kind", "sha256", "record_id", "time"])
    write_json(out / "metadata.json", metadata)
    write_json(out / "boundary_review.json", boundary_records)
    write_json(out / "unrecognized_files.json", ignored)
    event_counts = defaultdict(Counter)
    for row in rows:
        key = (row["event_id"], row["original_split"])
        event_counts[key]["pairs"] += 1
        event_counts[key]["blocked"] += row["status"] == "blocked"
        for field in FIELDS:
            if field.startswith("n_"):
                event_counts[key][field] += int(row[field] or 0)
    write_json(out / "summary.json", {"pairs": len(rows), "blocked": sum(r["status"] == "blocked" for r in rows),
               "events": [{"event_id": e, "original_split": s, **c} for (e, s), c in sorted(event_counts.items())],
               "note": "Counts with blocked records can be incomplete. No geographic leakage or alignment clearance."})
    write_json(out / "run.json", provenance("audit", raw_root=str(root), boundary_tolerance=tolerance,
               manifest_sha256=sha256(out / "manifest.csv")))
    print(f"Audit saved to {out}. No files repaired or removed.")


def selection(args):
    run = read_json(args.audit / "run.json")
    if sha256(args.audit / "manifest.csv") != run["manifest_sha256"]:
        raise ValueError("Audit manifest changed; generate a new audit")
    rows = read_csv(args.audit / "manifest.csv")
    # Safety filter for the agreed zero-shot experiment. Never sample its target.
    candidates = [r for r in rows if r["status"] != "blocked"
                  and r["original_split"] in {"train", "tier1", "tier3"}
                  and r["event_id"] not in args.exclude_event]
    if not candidates:
        raise ValueError("No eligible development pairs. Review original split detection; do not guess it.")
    rng = random.Random(args.seed)
    # Round-robin event sampling, then shuffled within events. NOT class stratification.
    buckets = defaultdict(list)
    for row in sorted(candidates, key=lambda r: r["record_id"]):
        buckets[row["event_id"]].append(row)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    chosen = []
    while buckets and len(chosen) < args.count:
        for event in sorted(list(buckets)):
            chosen.append(buckets[event].pop())
            if not buckets[event]:
                del buckets[event]
            if len(chosen) == args.count:
                break
    out = new_output(args.out, run["raw_root"])
    write_csv(out / "selection.csv", chosen, FIELDS)
    write_json(out / "run.json", provenance("select", raw_root=run["raw_root"], seed=args.seed,
               boundary_tolerance=run.get("boundary_tolerance", 0.0),
               excluded_events=args.exclude_event, audit_manifest_sha256=run["manifest_sha256"],
               selection_sha256=sha256(out / "selection.csv"), requested=args.count, selected=len(chosen),
               sampling="event round-robin; random within event; not class stratified; development review only"))
    print(f"Selected {len(chosen)} review pairs in {out}. This is not a training/test split.")


def panel(image_path, labels):
    colors = np.zeros((256, 3), dtype=np.uint8)
    colors[1:5] = [(55, 180, 90), (250, 210, 45), (245, 130, 35), (220, 40, 55)]
    colors[255] = (170, 80, 220)
    rgb = read_rgb(image_path)
    overlay = rgb.copy()
    inside = labels != 0
    overlay[inside] = (.55 * rgb[inside] + .45 * colors[labels[inside]]).astype(np.uint8)
    return Image.fromarray(rgb), Image.fromarray(overlay)


def render(args):
    run = read_json(args.selection / "run.json")
    if sha256(args.selection / "selection.csv") != run["selection_sha256"]:
        raise ValueError("Selection changed; generate a new selection")
    root = Path(run["raw_root"])
    rows = read_csv(args.selection / "selection.csv")
    out = new_output(args.out, root)
    results = []
    for row in rows:
        record = row["record_id"]
        try:
            paths = {s: source_path(root, row[s]) for s in SLOTS}
            for slot, path in paths.items():
                if sha256(path) != row[slot + "_sha256"]:
                    raise ValueError(f"Source changed since audit: {slot}")
            width, height = int(row["width"]), int(row["height"])
            tolerance = run.get("boundary_tolerance", 0.0)
            _, pre = load_features(paths["pre_label"], width, height, post=False, boundary_tolerance=tolerance)
            _, post = load_features(paths["post_label"], width, height, post=True, boundary_tolerance=tolerance)
            pre_mask, pre_instances, pre_ids = rasterize(pre, width, height)
            damage, instances, ids = rasterize(post, width, height)
            dest = out / record
            dest.mkdir()
            Image.fromarray((pre_mask > 0).astype(np.uint8)).save(dest / "pre_building.png")
            Image.fromarray((instances > 0).astype(np.uint8)).save(dest / "post_building.png")
            Image.fromarray(damage).save(dest / "damage.png")
            np.save(dest / "pre_instances.npy", pre_instances, allow_pickle=False)
            np.save(dest / "post_instances.npy", instances, allow_pickle=False)
            write_json(dest / "instances.json", {"pre": pre_ids, "post": ids})
            pre_raw, pre_overlay = panel(paths["pre_image"], pre_mask)
            post_raw, post_overlay = panel(paths["post_image"], damage)
            canvas = Image.new("RGB", (2 * width, 2 * height + 90), "white")
            for image, xy in zip((pre_raw, post_raw, pre_overlay, post_overlay),
                                 ((0, 50), (width, 50), (0, height + 50), (width, height + 50))):
                canvas.paste(image, xy)
            draw = ImageDraw.Draw(canvas)
            draw.text((8, 5), f"{row['pair_id']} | top: pre / post | bottom: pre footprints / damage", fill="black")
            draw.text((8, 25), "Damage: green=none yellow=minor orange=major red=destroyed purple=unknown", fill="black")
            draw.text((8, 2 * height + 55), "Review targets only. No model predictions. Pixel coordinates.", fill="black")
            canvas.save(dest / "review.png")
            results.append({"record_id": record, "status": "rendered", "detail": "", "human_decision": "", "review_notes": ""})
        except Exception as exc:
            results.append({"record_id": record, "status": "blocked", "detail": f"{type(exc).__name__}:{exc}", "human_decision": "", "review_notes": ""})
    write_csv(out / "review.csv", results, ["record_id", "status", "detail", "human_decision", "review_notes"])
    write_json(out / "run.json", provenance("render", selection_sha256=run["selection_sha256"],
               boundary_tolerance=run.get("boundary_tolerance", 0.0),
               raw_root=str(root), rasterization="pixel-center including boundary; no repair; overlaps/vanishing objects rejected"))
    print(f"Review artifacts saved to {out}; {sum(r['status'] == 'blocked' for r in results)} blocked pairs. Inspect review.csv.")


def main():
    parser = argparse.ArgumentParser(description="xBD preprocessing review tools. No ML training or inference.")
    subs = parser.add_subparsers(dest="command", required=True)
    audit_parser = subs.add_parser("audit", help="Read extracted raw files and write an integrity report")
    audit_parser.add_argument("--raw", type=Path, required=True)
    audit_parser.add_argument("--out", type=Path, required=True)
    audit_parser.add_argument("--boundary-tolerance", type=float, default=0.0,
                              help="Explicit allowed subpixel boundary overrun; geometry stays unchanged (0..0.1 pixels)")
    audit_parser.set_defaults(action=audit)
    select_parser = subs.add_parser("select", help="Select a development-only review pilot")
    select_parser.add_argument("--audit", type=Path, required=True)
    select_parser.add_argument("--out", type=Path, required=True)
    select_parser.add_argument("--count", type=int, default=40)
    select_parser.add_argument("--seed", type=int, default=2026)
    select_parser.add_argument("--exclude-event", action="append", default=["mexico-earthquake"])
    select_parser.set_defaults(action=selection)
    render_parser = subs.add_parser("render", help="Explicitly generate review masks and overlays")
    render_parser.add_argument("--selection", type=Path, required=True)
    render_parser.add_argument("--out", type=Path, required=True)
    render_parser.set_defaults(action=render)
    args = parser.parse_args()
    if hasattr(args, "boundary_tolerance") and not 0 <= args.boundary_tolerance <= .1:
        parser.error("Boundary tolerance must be between 0 and 0.1 pixels")
    if hasattr(args, "count") and args.count <= 0:
        parser.error("--count must be positive")
    try:
        args.action(args)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
