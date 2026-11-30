"""Small, explicit building blocks; no training or automatic label repair."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from shapely import from_wkt, intersects_xy

CLASSES = {"no-damage": 1, "minor-damage": 2, "major-damage": 3, "destroyed": 4}
UNKNOWN = {None, "un-classified", "unclassified"}
IGNORE = 255


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def new_output(path, raw_root):
    """Never overwrite a prior run or write inside the source dataset."""
    path, raw_root = Path(path).resolve(), Path(raw_root).resolve()
    if path == raw_root or raw_root in path.parents:
        raise ValueError("Output must be outside the raw dataset.")
    path.mkdir(parents=True, exist_ok=False)
    return path


def source_path(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not relative or path == root or root not in path.parents:
        raise ValueError(f"Invalid source path: {relative!r}")
    return path


def read_rgb(path):
    """Read PNG or the audited three-channel integer GeoTIFF format losslessly."""
    if Path(path).suffix.lower() in {".tif", ".tiff"}:
        import tifffile
        array = tifffile.imread(path)
        if array.ndim != 3 or array.shape[2] != 3 or array.dtype.kind not in "ui":
            raise ValueError("GeoTIFF must have three integer channels in HWC order")
        if array.min() < 0 or array.max() > 255:
            raise ValueError("GeoTIFF values outside 0..255; explicit radiometric policy required")
        return array.astype(np.uint8)
    with Image.open(path) as image:
        image.load()
        if image.mode != "RGB":
            raise ValueError(f"Expected RGB image, found {image.mode}; review before conversion")
        return np.array(image)


def image_info(path):
    array = read_rgb(path)
    height, width = array.shape[:2]
    digest = hashlib.sha256()
    digest.update(f"RGB:{width}:{height}:".encode())
    digest.update(array.tobytes())
    return width, height, digest.hexdigest()


def load_features(path, width, height, post, boundary_tolerance=0.0, boundary_log=None):
    """Validate xBD pixel-coordinate WKT. No clipping or geometry repair."""
    document = read_json(path)
    features = document.get("features", {}).get("xy")
    if not isinstance(features, list):
        raise ValueError("Expected features.xy list (pixel polygons)")
    parsed, ids = [], set()
    for index, feature in enumerate(features):
        props = feature.get("properties", {})
        uid = props.get("uid")
        if not isinstance(uid, str) or not uid or uid in ids:
            raise ValueError(f"Feature {index}: missing, invalid or repeated uid")
        ids.add(uid)
        geometry = from_wkt(feature["wkt"])
        if geometry.geom_type not in {"Polygon", "MultiPolygon"}:
            raise ValueError(f"{uid}: expected Polygon/MultiPolygon")
        if geometry.is_empty or not geometry.is_valid or geometry.area <= 0:
            raise ValueError(f"{uid}: empty, zero-area or invalid geometry")
        xmin, ymin, xmax, ymax = geometry.bounds
        if not np.isfinite(geometry.bounds).all():
            raise ValueError(f"{uid}: nonfinite coordinates")
        # Coordinates describe pixel edges: x=width and y=height are allowed.
        overrun = max(0, -xmin, -ymin, xmax - width, ymax - height)
        if overrun > boundary_tolerance:
            raise ValueError(f"{uid}: polygon outside image bounds; review, do not silently clip")
        if overrun and boundary_log is not None:
            boundary_log.append({"uid": uid, "overrun_pixels": overrun, "bounds": list(geometry.bounds)})
        subtype = props.get("subtype")
        if post and subtype not in CLASSES and subtype not in UNKNOWN:
            raise ValueError(f"{uid}: unsupported damage subtype {subtype!r}")
        parsed.append((uid, geometry, CLASSES.get(subtype, IGNORE) if post else 1))
    return document.get("metadata", {}), parsed


def rasterize(features, width, height):
    """Pixel-center inclusion, including boundaries; holes remain unfilled.

    Reject any overlapping occupied pixels or subpixel objects that disappear.
    Instance values are local to this image, mapped back to original UIDs.
    """
    damage = np.zeros((height, width), dtype=np.uint8)
    instances = np.zeros((height, width), dtype=np.uint32)
    mapping = []
    for local_id, (uid, geometry, label) in enumerate(features, start=1):
        xmin, ymin, xmax, ymax = geometry.bounds
        x0, y0 = max(0, int(np.floor(xmin))), max(0, int(np.floor(ymin)))
        x1, y1 = min(width, int(np.ceil(xmax))), min(height, int(np.ceil(ymax)))
        xx, yy = np.meshgrid(np.arange(x0, x1) + .5, np.arange(y0, y1) + .5)
        inside = intersects_xy(geometry, xx, yy)
        if not inside.any():
            raise ValueError(f"{uid}: no pixel centers inside polygon; requires review")
        region = instances[y0:y1, x0:x1]
        if np.any(region[inside] != 0):
            raise ValueError(f"{uid}: overlapping instance pixels; requires review")
        region[inside] = local_id
        damage[y0:y1, x0:x1][inside] = label
        mapping.append({"instance_id": local_id, "source_uid": uid, "label": label})
    return damage, instances, mapping
