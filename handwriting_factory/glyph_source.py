"""Validate one writer's cleanup job against the archived layers and input PDFs."""
import hashlib
import json
import re
from pathlib import Path

import pymupdf as pdf
from PIL import Image, ImageChops

from .factory import checked, read, sources


JOB = re.compile("[0-9a-f]{32}")
LAYERS = {"objects": "native_pixels", "candidate": "candidate_pixels", "neutral": "neutral_pixels"}


def _manifest(directory, job, writer, method):
    if not isinstance(job, str) or not JOB.fullmatch(job):
        raise ValueError("invalid source job")
    base = checked(directory / job)
    doc = json.loads(read(base / "manifest.json", 8_000_000))
    if (doc.get("writer_id") != writer or doc.get("job") != job or doc.get("method") != method
            or not isinstance(doc.get("records"), list) or not doc["records"]
            or doc["pages"] != len(doc["records"]) or doc.get("failed") or doc.get("errors")):
        raise ValueError("invalid source manifest")
    return base, doc


def _latest(directory):
    candidates = []
    for item in directory.iterdir():
        if JOB.fullmatch(item.name):
            manifest = checked(item) / "manifest.json"
            if manifest.exists():
                candidates.append((checked(manifest).stat().st_mtime_ns, item.name))
    if not candidates:
        raise ValueError("run clean first")
    return max(candidates)[1]


def _digest(path):
    with checked(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _geometry(path, records):
    digest = _digest(path)
    if any(r["pdf_sha256"] != digest for r in records):
        raise ValueError("input PDF checksum mismatch")
    transforms = {}
    with pdf.open(path) as doc:
        if doc.needs_pass or not doc.is_pdf:
            raise ValueError("unreadable source PDF")
        for row in records:
            number = row["page"]
            if row["total"] != len(doc) or not 1 <= number <= len(doc) or number in transforms:
                raise ValueError("invalid PDF page")
            page = doc[number-1]
            rect = page.rect
            # Same uniform rendering matrix as separation.isolate. Raster edges
            # are rounded outward, so width / image_width would introduce drift.
            zoom = 2000 / max(rect.width, rect.height)
            pixels = (rect * pdf.Matrix(zoom, zoom)).irect
            if page.rotation or row["size"] != [pixels.width, pixels.height]:
                raise ValueError("source page geometry mismatch")
            transforms[number] = dict(pixel_to_page=[1/zoom, 0, 0, 1/zoom, 0, 0],
                                      page_size=[rect.width, rect.height],
                                      unit="pt", origin="top-left")
    return transforms


def _png(path, size, mode="RGB"):
    with Image.open(checked(path), formats=["PNG"]) as image:
        if image.mode != mode or list(image.size) != size:
            raise ValueError("layer geometry mismatch")
        return image.copy()


def _verify_layers(original, cleaned, row, excluded):
    size = row["size"]
    merged = None
    for name, metric in LAYERS.items():
        path = original / (name + ".png")
        if path.exists() != bool(row[metric]):
            raise ValueError("separation layer inventory mismatch")
        if row[metric]:
            layer = _png(path, size)
            merged = layer if merged is None else ImageChops.darker(merged, layer)
    if merged is None:
        if cleaned.exists():
            raise ValueError("unexpected cleanup layer")
        return None
    checked(cleaned)
    path = cleaned / "clean.png"
    clean = _png(path, size)
    removed = _png(cleaned / "removed.png", size)
    reasons = _png(cleaned / "mask.png", size, "L")
    counts = reasons.histogram()
    if counts[1:5] != excluded or any(counts[5:]):
        raise ValueError("cleanup layer reconstruction counts mismatch")
    mask = reasons.point(lambda v: 255 if v else 0)
    white = Image.new("RGB", merged.size, "white")
    if (clean != Image.composite(white, merged, mask)
            or removed != Image.composite(merged, white, mask)):
        raise ValueError("cleanup layer reconstruction mismatch")
    return path


def load_pages(root: Path, writer_id: str, cleanup_job: str | None = None):
    """Caller checks authorization. Keep all disk lookups within this writer."""
    if not re.fullmatch("[a-z0-9一-鿿][a-z0-9一-鿿_-]{0,63}", writer_id):
        raise ValueError("invalid writer ID")
    checked(root)
    source = checked(checked(root / "INPUT") / writer_id)
    writer = checked(checked(root / "PROCESSING") / writer_id)
    directory = checked(writer / "cleanup")
    if cleanup_job is None:
        cleanup_job = _latest(directory)
    cleaned, job = _manifest(directory, cleanup_job, writer_id, "cleanup-v2")
    original, parent = _manifest(checked(writer / "separation"), job["parent"],
                                 writer_id, "pdf-layers-v2")
    if parent["failed"] != 0 or parent["pages"] != job["pages"]:
        raise ValueError("incomplete source job")

    # Index checked input files by exact relative name. Never join a manifest
    # path to the input directory (traversal, absolute paths, NTFS aliases).
    inputs = {p.relative_to(source).as_posix(): p for p, error in sources(source, True) if not error}
    groups = {}
    keys = set()
    for row, upstream in zip(job["records"], parent["records"], strict=True):
        key = row["key"]
        if (type(row["page"]) is not int or not re.fullmatch(r"d[0-9]+-p[0-9]+", key)
                or key in keys or int(key.split("-p")[1]) != row["page"]
                or any(row[k] != upstream[k] for k in ("key", "page", "source", "pdf_sha256", "group"))
                or row["source"] not in inputs):
            raise ValueError("invalid source page linkage")
        keys.add(key)
        groups.setdefault(row["source"], []).append(upstream)
    geometry = {name: _geometry(inputs[name], rows) for name, rows in groups.items()}
    pages = []
    for row, upstream in zip(job["records"], parent["records"], strict=True):
        key = row["key"]
        path = _verify_layers(checked(original / key), cleaned / key, upstream, row.get("excluded"))
        if path is not None:
            if row.get("review_only") is not (row["group"] in ("neutral", "sparse")):
                raise ValueError("cleanup review status mismatch")
            pages.append(dict(row, path=path, clean_sha256=_digest(path), size=upstream["size"],
                              transform=geometry[row["source"]][row["page"]]))
    return cleanup_job, job["parent"], pages
