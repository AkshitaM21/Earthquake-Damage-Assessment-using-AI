"""List a split gzip/tar archive without merging or extracting its contents.

Uses Python's standard library only. Run --help for instructions.
"""

import argparse
import csv
import io
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile
import time
from datetime import datetime, timezone


class JoinedParts(io.RawIOBase):
    """Present explicitly ordered files as one bounded-memory, read-only stream."""

    def __init__(self, paths):
        super().__init__()
        self.paths = iter(paths)
        self.current = None
        self.bytes_read = 0
        self.last_progress = time.monotonic()

    def readable(self):
        return True

    def readinto(self, buffer):
        while True:
            if self.current is None:
                path = next(self.paths, None)
                if path is None:
                    return 0
                self.current = path.open("rb")
                print(f"Reading {path.name}", flush=True)
            count = self.current.readinto(buffer)
            if count:
                self.bytes_read += count
                if time.monotonic() - self.last_progress >= 10:
                    print(f"Compressed input read: {self.bytes_read / 2**30:.2f} GiB", flush=True)
                    self.last_progress = time.monotonic()
                return count
            self.current.close()
            self.current = None

    def close(self):
        if self.current is not None:
            self.current.close()
        super().close()


def describe(member):
    path = PurePosixPath(member.name)
    parts = path.parts
    # Preserve observed names (e.g. "hold"); do not guess split semantics.
    partition = parts[1] if len(parts) >= 2 else "(root)"
    folder = parts[2] if len(parts) >= 3 else "(root)"
    kind = "file" if member.isfile() else "directory" if member.isdir() else "other"
    return {"path": member.name, "kind": kind, "bytes": member.size,
            "partition": partition, "folder": folder, "extension": path.suffix.lower(),
            "unsafe_path": path.is_absolute() or ".." in parts or "\\" in member.name or ":" in member.name}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parts", type=Path, required=True, help="Folder containing parts aa through af")
    parser.add_argument("--out", type=Path, required=True, help="New report folder, outside the parts folder")
    args = parser.parse_args()
    root, out = args.parts.resolve(), args.out.resolve()
    paths = [root / f"xview2_geotiff.tgz.part-a{x}" for x in "abcdef"]
    for path in paths:
        if not path.is_file():
            parser.error(f"Missing part: {path}")
    if out == root or root in out.parents:
        parser.error("Keep reports outside the original download folder")
    if out.exists():
        parser.error("Output already exists. Use a new name, e.g. archive_inventory_v2")
    before = [{"name": p.name, "bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns} for p in paths]
    out.mkdir(parents=True, exist_ok=False)
    summary = {"status": "in_progress", "started_utc": datetime.now(timezone.utc).isoformat(),
               "source_folder": str(root), "parts": before, "entries": 0,
               "regular_files": 0, "regular_file_bytes": 0, "unsafe_paths": 0,
               "note": "Archive listing only. No extraction, image decoding, annotation validation, or checksum verification."}
    groups = {}
    summary_path = out / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    error = None
    try:
        with (out / "inventory.csv").open("w", newline="", encoding="utf-8") as report:
            writer = csv.DictWriter(report, fieldnames=["path", "kind", "bytes", "partition", "folder", "extension", "unsafe_path"])
            writer.writeheader()
            with JoinedParts(paths) as joined, io.BufferedReader(joined) as stream:
                with tarfile.open(fileobj=stream, mode="r|gz") as archive:
                    for member in archive:
                        row = describe(member)
                        writer.writerow(row)
                        summary["entries"] += 1
                        summary["unsafe_paths"] += int(row["unsafe_path"])
                        if member.isfile():
                            summary["regular_files"] += 1
                            summary["regular_file_bytes"] += member.size
                            key = (row["partition"], row["folder"], row["extension"])
                            group = groups.setdefault(key, {"files": 0, "bytes": 0, "examples": []})
                            group["files"] += 1
                            group["bytes"] += member.size
                            if len(group["examples"]) < 3:
                                group["examples"].append(member.name)
                        if summary["entries"] % 1000 == 0:
                            report.flush()
                            print(f"Listed {summary['entries']:,} entries; now {member.name}", flush=True)
                summary["compressed_bytes_read"] = joined.bytes_read
        after = [{"name": p.name, "bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns} for p in paths]
        if before != after:
            raise RuntimeError("Source file size or modification time changed during scan")
        summary["status"] = "complete"
    except (Exception, KeyboardInterrupt) as exc:
        summary["status"] = "incomplete"
        error = f"{type(exc).__name__}: {exc}"
        summary["error"] = error
    finally:
        summary["groups"] = [{"partition": k[0], "folder": k[1], "extension": k[2], **v}
                             for k, v in sorted(groups.items())]
        summary["finished_utc"] = datetime.now(timezone.utc).isoformat()
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if error:
        print(f"Scan incomplete: {error}\nPartial reports: {out}", file=sys.stderr)
        return 1
    print("\nPartition / folder / extension : files | uncompressed GiB")
    for group in summary["groups"]:
        print(f"{group['partition']} / {group['folder']} / {group['extension']} : "
              f"{group['files']:,} | {group['bytes'] / 2**30:.2f}")
    print(f"\nInventory complete: {out}\nNo dataset files were extracted or modified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
