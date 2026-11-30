import io
import unittest
from extract_pilot import plan_rows, copy_exact


def records(partition, event, number=0):
    return [{"path": f"geotiffs/{partition}/{folder}/{event}_{number:08d}_{time}_disaster.{ext}",
             "kind": "file", "bytes": "10"}
            for folder, ext in (("images", "tif"), ("labels", "json")) for time in ("pre", "post")]


class ExtractionTests(unittest.TestCase):
    def test_complete_development_pairs_only(self):
        rows = records("tier1", "source") + records("tier1", "mexico-earthquake") + records("hold", "other")
        rows += records("tier1", "incomplete")[:-1]
        pairs, files = plan_rows(rows, count=1)
        self.assertEqual(pairs, ["source_00000000"])
        self.assertEqual(len(files), 4)
        self.assertEqual(plan_rows(rows, count=1), (pairs, files))

    def test_duplicates_rejected(self):
        rows = records("tier1", "source")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            plan_rows(rows + rows[:1], count=1)

    def test_truncated_member_detected(self):
        with self.assertRaisesRegex(ValueError, "Truncated"):
            copy_exact(io.BytesIO(b"short"), io.BytesIO(), 10)

    def test_exact_copy(self):
        output = io.BytesIO()
        digest = copy_exact(io.BytesIO(b"abcd"), output, 4)
        self.assertEqual(output.getvalue(), b"abcd")
        self.assertEqual(len(digest), 64)
