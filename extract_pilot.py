"""Plan (default) or explicitly extract a small tier1 development pilot. No ML."""
import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import random
import re
import shutil
import tarfile

from inspect_archive import JoinedParts, describe


def plan_rows(rows, count=40, seed=2026):
    pattern = re.compile(r"^geotiffs/tier1/(images|labels)/(.+)_(pre|post)_disaster\.(tif|json)$")
    pairs = defaultdict(dict)
    seen = set()
    for row in rows:
        name = row["path"]
        match = pattern.fullmatch(name)
        if not match or row["kind"] != "file":
            continue
        folder, pair, time, ext = match.groups()
        if (folder, ext) not in {("images", "tif"), ("labels", "json")}:
            continue
        if name in seen:
            raise ValueError(f"Duplicate archive member: {name}")
        seen.add(name)
        if describe(tarfile.TarInfo(name))["unsafe_path"]:
            raise ValueError(f"Unsafe member: {name}")
        if pair.rsplit("_", 1)[0] == "mexico-earthquake":
            continue
        size = int(row["bytes"])
        if size < 0:
            raise ValueError("Negative member size")
        pairs[pair][(folder, time)] = {"path": name, "bytes": size}
    buckets = defaultdict(list)
    for pair, members in sorted(pairs.items()):
        if len(members) == 4:
            buckets[pair.rsplit("_", 1)[0]].append(pair)
    rng = random.Random(seed)
    for values in buckets.values():
        rng.shuffle(values)
    chosen = []
    while buckets and len(chosen) < count:
        for event in sorted(list(buckets)):
            chosen.append(buckets[event].pop())
            if not buckets[event]:
                del buckets[event]
            if len(chosen) == count:
                break
    if len(chosen) != count:
        raise ValueError(f"Only {len(chosen)} complete eligible pairs; requested {count}")
    files = [member for pair in chosen for _, member in sorted(pairs[pair].items())]
    return chosen, files


def copy_exact(source, destination, size):
    digest = hashlib.sha256()
    remaining = size
    while remaining:
        chunk = source.read(min(1024 * 1024, remaining))
        if not chunk:
            raise ValueError("Truncated archive member")
        destination.write(chunk)
        digest.update(chunk)
        remaining -= len(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=Path("outputs/archive_inventory_v1"))
    parser.add_argument("--out", type=Path, default=Path("data/raw/xbd_pilot_v1"))
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--extract", action="store_true", help="Actually extract the planned files; otherwise only print the plan")
    args = parser.parse_args()
    if not 1 <= args.count <= 100:
        parser.error("Pilot count must be between 1 and 100")
    summary = json.loads((args.inventory / "summary.json").read_text(encoding="utf-8"))
    if summary["status"] != "complete":
        parser.error("Inventory must be complete")
    with (args.inventory / "inventory.csv").open(newline="", encoding="utf-8") as stream:
        pairs, files = plan_rows(csv.DictReader(stream), args.count, args.seed)
    size = sum(f["bytes"] for f in files)
    print(f"Pilot: {len(pairs)} pairs, {len(files)} files, {size / 2**30:.3f} GiB")
    print("Partition: tier1 only. Mexico-earthquake, test and hold excluded.")
    print(f"Destination: {args.out.resolve()}")
    if not args.extract:
        print("Plan only. Nothing extracted. Add --extract to run.")
        return
    root, out = Path(summary["source_folder"]).resolve(), args.out.resolve()
    if out == root or root in out.parents or out.exists():
        parser.error("Use a new output directory outside the original download folder")
    paths = [root / f"xview2_geotiff.tgz.part-a{x}" for x in "abcdef"]
    expected_parts = summary["parts"]
    def unchanged():
        return [{"name": p.name, "bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
                for p in paths] == expected_parts
    if not unchanged():
        parser.error("Archive part metadata changed since inventory; investigate first")
    ancestor = out.parent
    while not ancestor.exists():
        ancestor = ancestor.parent
    if shutil.disk_usage(ancestor).free < size + 2**30:
        parser.error("Insufficient free space for pilot plus a 1 GiB reserve")
    out.mkdir(parents=True, exist_ok=False)
    report = {"status": "in_progress", "seed": args.seed, "pairs": pairs, "files": files,
              "bytes": size, "purpose": "Development review only; event-balanced sampling, not class stratification",
              "inventory_sha256": hashlib.sha256((args.inventory / "inventory.csv").read_bytes()).hexdigest(),
              "source_parts": expected_parts, "extracted": []}
    log = out / "extraction.json"
    log.write_text(json.dumps(report, indent=2), encoding="utf-8")
    remaining = {f["path"]: f["bytes"] for f in files}
    try:
        with io.BufferedReader(JoinedParts(paths)) as stream:
            with tarfile.open(fileobj=stream, mode="r|gz") as archive:
                for member in archive:
                    if member.name not in remaining:
                        continue
                    if not member.isfile() or member.size != remaining[member.name] or describe(member)["unsafe_path"]:
                        raise ValueError(f"Member differs from inventory: {member.name}")
                    destination = out.joinpath(*PurePosixPath(member.name).parts).resolve()
                    if out not in destination.parents:
                        raise ValueError("Member escapes destination")
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with archive.extractfile(member) as source, destination.open("xb") as target:
                        digest = copy_exact(source, target, member.size)
                    report["extracted"].append({"path": member.name, "sha256": digest, "bytes": member.size})
                    del remaining[member.name]
                    if len(report["extracted"]) % 20 == 0:
                        print(f"Extracted {len(report['extracted'])}/{len(files)} files", flush=True)
                    if not remaining:
                        break
        if remaining:
            raise ValueError(f"Archive ended with {len(remaining)} selected files missing")
        if not unchanged():
            raise ValueError("Archive parts changed while reading")
        report["status"] = "complete"
    except BaseException as exc:
        report["status"] = "incomplete"
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        log.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Pilot extraction complete: {out}\nOriginal parts unchanged. No preprocessing or ML ran.")


if __name__ == "__main__":
    main()
