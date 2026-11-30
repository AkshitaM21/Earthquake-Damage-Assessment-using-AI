"""In-memory stream tests; no real archive or model is accessed."""
from contextlib import redirect_stdout
import io
import tarfile
import unittest

from inspect_archive import JoinedParts, describe


class MemoryPart:
    name = "synthetic.part"

    def __init__(self, data):
        self.data = data

    def open(self, mode):
        assert mode == "rb"
        return io.BytesIO(self.data)


class ArchiveInventoryTests(unittest.TestCase):
    def test_stream_reads_across_parts_and_empty_part(self):
        with redirect_stdout(io.StringIO()):
            with io.BufferedReader(JoinedParts([MemoryPart(b"ab"), MemoryPart(b""), MemoryPart(b"cdef")])) as stream:
                self.assertEqual(stream.read(3), b"abc")
                self.assertEqual(stream.read(), b"def")

    def test_tar_gzip_spanning_arbitrary_part_boundary(self):
        data = io.BytesIO()
        with tarfile.open(fileobj=data, mode="w:gz") as archive:
            info = tarfile.TarInfo("geotiffs/train/labels/example.json")
            info.size = 2
            archive.addfile(info, io.BytesIO(b"{}"))
        packed = data.getvalue()
        with redirect_stdout(io.StringIO()):
            with io.BufferedReader(JoinedParts([MemoryPart(packed[:17]), MemoryPart(packed[17:])])) as stream:
                with tarfile.open(fileobj=stream, mode="r|gz") as archive:
                    rows = [describe(member) for member in archive]
        self.assertEqual(rows[0]["partition"], "train")
        self.assertEqual(rows[0]["folder"], "labels")
        self.assertEqual(rows[0]["bytes"], 2)

    def test_unsafe_paths_flagged(self):
        self.assertTrue(describe(tarfile.TarInfo("../../outside"))["unsafe_path"])
        self.assertTrue(describe(tarfile.TarInfo("C:/outside"))["unsafe_path"])
        self.assertFalse(describe(tarfile.TarInfo("geotiffs/hold/images/a.tif"))["unsafe_path"])
