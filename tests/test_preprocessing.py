"""Synthetic integrity tests only: small invented pixels, no ML or real data."""

import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
from shapely.geometry import Polygon

from xbdprep.__main__ import audit, render, selection
from xbdprep.core import load_features, new_output, rasterize, read_csv, read_json, sha256, source_path


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.raw = self.base / "raw"
        self.raw.mkdir()

    def pair(self, event="source-event", split="train", number=0, subtype="destroyed"):
        folder = self.raw / split
        for name in ("images", "labels"):
            (folder / name).mkdir(parents=True, exist_ok=True)
        name = f"{event}_{number:08d}"
        for time in ("pre", "post"):
            Image.new("RGB", (12, 12), (number + 1, 25, 40 if time == "pre" else 80)).save(
                folder / "images" / f"{name}_{time}_disaster.png")
            props = {"uid": "building-1", "feature_type": "building"}
            if time == "post":
                props["subtype"] = subtype
            doc = {"features": {"xy": [{"wkt": "POLYGON ((1 1, 5 1, 5 5, 1 5, 1 1))", "properties": props}]},
                   "metadata": {"sensor": "synthetic"}}
            (folder / "labels" / f"{name}_{time}_disaster.json").write_text(json.dumps(doc), encoding="utf-8")
        return folder, name

    def run_audit(self):
        out = self.base / "audit"
        with redirect_stdout(io.StringIO()):
            audit(argparse.Namespace(raw=self.raw, out=out))
        return out

    def select(self, audit_dir, out=None):
        out = out or self.base / "selection"
        with redirect_stdout(io.StringIO()):
            selection(argparse.Namespace(audit=audit_dir, out=out, count=40, seed=2026,
                                         exclude_event=["mexico-earthquake"]))
        return out

    def test_unknown_damage_remains_ignore_and_building(self):
        folder, name = self.pair(subtype="un-classified")
        _, features = load_features(folder / "labels" / f"{name}_post_disaster.json", 12, 12, True)
        damage, instances, _ = rasterize(features, 12, 12)
        self.assertEqual(damage[2, 2], 255)
        self.assertEqual(instances[2, 2], 1)
        self.assertEqual(damage[9, 9], 0)

    def test_missing_post_subtype_is_not_undamaged(self):
        folder, name = self.pair()
        path = folder / "labels" / f"{name}_post_disaster.json"
        doc = read_json(path)
        del doc["features"]["xy"][0]["properties"]["subtype"]
        path.write_text(json.dumps(doc), encoding="utf-8")
        _, features = load_features(path, 12, 12, True)
        self.assertEqual(features[0][2], 255)

    def test_hole_is_background(self):
        geometry = Polygon([(0, 0), (8, 0), (8, 8), (0, 8)],
                           holes=[[(2, 2), (6, 2), (6, 6), (2, 6)]])
        damage, instances, _ = rasterize([("a", geometry, 4)], 10, 10)
        self.assertEqual(damage[3, 3], 0)
        self.assertEqual(instances[3, 3], 0)
        self.assertEqual(damage[1, 1], 4)

    def test_overlap_rejected_instead_of_overwriting(self):
        geometry = Polygon([(1, 1), (5, 1), (5, 5), (1, 5)])
        with self.assertRaisesRegex(ValueError, "overlapping"):
            rasterize([("a", geometry, 1), ("b", geometry, 4)], 12, 12)

    def test_subpixel_object_requires_review(self):
        geometry = Polygon([(0, 0), (.1, 0), (.1, .1), (0, .1)])
        with self.assertRaisesRegex(ValueError, "no pixel centers"):
            rasterize([("a", geometry, 4)], 12, 12)

    def test_orphan_labels_and_missing_images_are_reported(self):
        folder, name = self.pair()
        (folder / "images" / f"{name}_post_disaster.png").unlink()
        out = self.run_audit()
        row = read_csv(out / "manifest.csv")[0]
        self.assertEqual(row["status"], "blocked")
        self.assertIn("post_image:expected_one_found_0", row["flags"])

    def test_invalid_geometry_blocks_record(self):
        folder, name = self.pair()
        path = folder / "labels" / f"{name}_post_disaster.json"
        doc = read_json(path)
        doc["features"]["xy"][0]["wkt"] = "POLYGON ((0 0, 5 5, 0 5, 5 0, 0 0))"
        path.write_text(json.dumps(doc), encoding="utf-8")
        out = self.run_audit()
        self.assertEqual(read_csv(out / "manifest.csv")[0]["status"], "blocked")

    def test_holdout_and_earthquake_excluded_from_pilot(self):
        self.pair()
        self.pair("mexico-earthquake")
        self.pair("unseen-event", "holdout")
        audit_dir = self.run_audit()
        first = self.select(audit_dir)
        second = self.select(audit_dir, self.base / "selection2")
        self.assertEqual(sha256(first / "selection.csv"), sha256(second / "selection.csv"))
        self.assertEqual([r["event_id"] for r in read_csv(first / "selection.csv")], ["source-event"])

    def test_duplicates_across_partitions_reported(self):
        self.pair(split="train")
        self.pair(split="test")
        out = self.run_audit()
        rows = read_csv(out / "manifest.csv")
        self.assertEqual(len({r["record_id"] for r in rows}), 2)
        self.assertTrue(read_csv(out / "duplicates.csv"))

    def test_end_to_end_preserves_raw_and_exports_uint32_instances(self):
        self.pair()
        before = {str(p): sha256(p) for p in self.raw.rglob("*") if p.is_file()}
        selected = self.select(self.run_audit())
        out = self.base / "render"
        with redirect_stdout(io.StringIO()):
            render(argparse.Namespace(selection=selected, out=out))
        row = read_csv(out / "review.csv")[0]
        self.assertEqual(row["status"], "rendered")
        instances = np.load(out / row["record_id"] / "post_instances.npy", allow_pickle=False)
        self.assertEqual(instances.dtype, np.uint32)
        with Image.open(out / row["record_id"] / "damage.png") as image:
            self.assertEqual(image.getpixel((2, 2)), 4)
        after = {str(p): sha256(p) for p in self.raw.rglob("*") if p.is_file()}
        self.assertEqual(before, after)

    def test_changed_source_blocked_during_render(self):
        folder, name = self.pair()
        selected = self.select(self.run_audit())
        Image.new("RGB", (12, 12), "red").save(folder / "images" / f"{name}_post_disaster.png")
        out = self.base / "render"
        with redirect_stdout(io.StringIO()):
            render(argparse.Namespace(selection=selected, out=out))
        row = read_csv(out / "review.csv")[0]
        self.assertEqual(row["status"], "blocked")
        self.assertIn("Source changed", row["detail"])

    def test_output_and_path_safety(self):
        with self.assertRaises(ValueError):
            new_output(self.raw / "derived", self.raw)
        with self.assertRaises(ValueError):
            source_path(self.raw, "../outside.png")
        output = self.base / "existing"
        output.mkdir()
        with self.assertRaises(FileExistsError):
            new_output(output, self.raw)


if __name__ == "__main__":
    unittest.main()
