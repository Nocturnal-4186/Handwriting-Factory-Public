"""Writer-scoped OCR candidates and reproducible, read-only crop verification."""
import hashlib
import io
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
from PIL import Image

from .factory import checked, folder, read, save
from .glyph_source import load_pages
from .print_model import ChineseLines
from .segment import split

METHOD = "glyphs-v1"
MAX_JSON = 128_000_000


def sha(data):
    return hashlib.sha256(data).hexdigest()


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{32}", value):
        raise ValueError("invalid job identifier")
    return value


def authorize(root, writer, job=None):
    if not re.fullmatch("[a-z0-9一-鿿][a-z0-9一-鿿_-]{0,63}", writer):
        raise ValueError("invalid writer")
    src = checked(checked(root / "INPUT") / writer)
    auth = json.loads(read(src / "authorization.json", 16384))
    if (auth.get("writer_id") != writer or auth.get("separate") is not True
            or not str(auth.get("separation_reference") or "").strip()
            or auth.get("revoked") is True):
        raise ValueError("missing or revoked separation permission")
    workspace = checked(checked(root / "PROCESSING") / writer)
    permission = auth
    if "glyphs" not in auth and (workspace / "glyph-permission.json").exists():
        permission = json.loads(read(workspace / "glyph-permission.json", 16384))
        if job is None or permission.get("job") != job:
            raise ValueError("local trial permission only covers verification of its existing job")
    ref = permission.get("glyph_reference")
    if (permission.get("writer_id") != writer or permission.get("glyphs") is not True
            or not isinstance(ref, str) or not ref.strip() or permission.get("revoked") is True):
        raise ValueError("missing local OCR and glyph permission")
    return workspace, ref


def index_by_character(records):
    index = defaultdict(list)
    seen = set()
    for row in records:
        key = row["character"], row["image_sha256"]
        if key not in seen:
            index[row["character"]].append(row["glyph_id"])
            seen.add(key)
    return dict(index)


def extract(writer, page, data, lines, model, directory, verify):
    """Same coordinates for OCR, the review page and the RGB crop."""
    with Image.open(io.BytesIO(data)) as im:
        rgb = im.convert("RGB")
    if list(rgb.size) != page["size"] or sha(data) != page["clean_sha256"]:
        raise ValueError("clean page changed")
    source = {k: page[k] for k in ("key", "source", "pdf_sha256", "page", "size",
                                   "transform", "group", "clean_sha256", "review_only")}
    # Suppress duplicate proposals at exactly the same location, keep all raw OCR lines.
    seen = set()
    for item in split(np.asarray(rgb), lines):
        box = list(item["box"])
        l, t, r, b = box
        char, score = item["character"], item["confidence"]
        if (not 0 <= l < r <= rgb.width or not 0 <= t < b <= rgb.height
                or len(char) != 1 or not char.isprintable() or char.isspace()
                or not math.isfinite(score) or not 0 <= score <= 1):
            raise ValueError("invalid OCR proposal")
        key = (writer, page["source"], page["pdf_sha256"], page["page"], page["clean_sha256"], box, char)
        gid = sha(json.dumps(key).encode())
        if gid in seen:
            continue
        seen.add(gid)
        path = directory / (gid + ".png")
        crop = rgb.crop(box)
        if verify:
            payload = read(path, 32_000_000)
            with Image.open(io.BytesIO(payload)) as stored:
                if (stored.format != "PNG" or stored.mode != "RGB" or stored.size != crop.size
                        or stored.tobytes() != crop.tobytes()):
                    raise ValueError("crop differs from source")
        else:
            buf = io.BytesIO()
            crop.save(buf, format="PNG")
            payload = buf.getvalue()
            with path.open("xb") as stream:
                stream.write(payload)
        flags = list(item["flags"])
        if page["review_only"]:
            flags.append("review_only")
        if page["group"] in ("bitmap", "neutral"):
            flags.append("possible_print")
        yield dict(writer_id=writer, glyph_id=gid, character=char,
                   image="images/" + path.name, image_sha256=sha(payload),
                   category=item["category"], flags=flags, origin="captured",
                   review="pending", confidence=score, scoring="ocr-line",
                   evidence=dict(**source, box=box, line_index=item["line_index"], model=model))


def build(root: Path, writer: str, engine=None):
    from .glyph_review import render
    workspace, ref = authorize(root, writer)
    cleanup, separation, pages = load_pages(root, writer)
    if not pages:
        raise ValueError("no cleaned layers")
    engine = engine or ChineseLines()
    store = folder(workspace, "glyphs")
    job = uuid4().hex
    dest = store / job
    with TemporaryDirectory(dir=store) as tmp:
        stage = Path(tmp)
        images = folder(stage, "images")
        copies = folder(stage, "pages")
        cache = folder(stage, "ocr")
        records, proposals = [], {}
        for page in pages:
            data = read(page["path"], 32_000_000)
            with Image.open(io.BytesIO(data)) as im:
                # Darkest channel preserves light, saturated pen strokes.
                gray = np.asarray(im.convert("RGB")).min(axis=2)
            lines = engine.detect(gray, cache)
            key = page["key"]
            proposals[key] = dict(lines=lines, clean_sha256=page["clean_sha256"])
            (copies / (key + ".png")).write_bytes(data)
            records.extend(extract(writer, page, data, lines, engine.version, images, False))
        index = index_by_character(records)
        doc = dict(method=METHOD, writer_id=writer, job=job, cleanup=cleanup,
                   separation=separation, reference=ref, model=engine.version,
                   input_mode="min-rgb", pages=proposals, records=records, index=index)
        save(stage / "manifest.json", doc)
        save(stage / "checksum.json", dict(sha256=sha(read(stage / "manifest.json", MAX_JSON))))
        render(stage)
        authorize(root, writer)
        stage.rename(dest)
    return dict(writer_id=writer, job=job, pages=len(pages), candidates=len(records),
                characters=len(index), report=str(dest / "review.html"))


def verify_job(root, writer, job):
    workspace, _ = authorize(root, writer, identifier(job))
    dest = checked(checked(workspace / "glyphs") / identifier(job))
    raw = read(dest / "manifest.json", MAX_JSON)
    if sha(raw) != json.loads(read(dest / "checksum.json", 1024))["sha256"]:
        raise ValueError("changed glyph manifest")
    doc = json.loads(raw)
    if (doc["method"] != METHOD or doc["job"] != job or doc["writer_id"] != writer
            or doc["input_mode"] != "min-rgb" or not doc["model"]):
        raise ValueError("glyph job mismatch")
    _, parent, pages = load_pages(root, writer, identifier(doc["cleanup"]))
    if parent != doc["separation"] or set(doc["pages"]) != {p["key"] for p in pages}:
        raise ValueError("glyph source mismatch")
    records = []
    images, copies = checked(dest / "images"), checked(dest / "pages")
    for page in pages:
        key = page["key"]
        info = doc["pages"][key]
        if info["clean_sha256"] != page["clean_sha256"]:
            raise ValueError("changed clean layer")
        data = read(copies / (key + ".png"), 32_000_000)
        records.extend(extract(writer, page, data, info["lines"], doc["model"], images, True))
    if records != doc["records"] or index_by_character(records) != doc["index"]:
        raise ValueError("glyph evidence mismatch")
    return dest, doc


def run(root, writer=None):
    writers = [writer] if writer else sorted(p.name for p in checked(root / "INPUT").iterdir())
    results = []
    engine = ChineseLines()
    for name in writers:
        try:
            results.append(build(root, name, engine))
        except Exception as exc:
            results.append(dict(writer_id=name, error=str(exc)))
    return results
