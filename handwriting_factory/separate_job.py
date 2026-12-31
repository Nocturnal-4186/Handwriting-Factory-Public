"""Stage three: bounded evaluation on authorized PDF documents."""
import hashlib
import json
import re
from uuid import uuid4

import pymupdf as pdf
from PIL import Image, ImageChops, ImageOps

from .factory import checked, folder, read, save, sources
from .separation import isolate, raster


def numbers(n):
    if n <= 32:
        return range(n)
    return sorted({0, 2, n-2, n-1, *(round(i*(n-1)/16) for i in range(1, 16))})


def fingerprint(page):
    # Match only exact rendered backgrounds within the same writer.
    image = raster(page, pdf.Matrix(2, 2), False)
    return hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()


def process_writer(source, output):
    auth = json.loads(read(source / "authorization.json", 16384))
    ref = auth.get("separation_reference")
    if (auth.get("writer_id") != source.name or auth.get("separate") is not True
            or not isinstance(ref, str) or not ref.strip()):
        raise ValueError("missing separation permission")
    job = uuid4().hex
    workspace = folder(folder(folder(output, source.name), "separation"), job)
    inputs = []
    errors = []
    matches = {}
    for path, error in sources(source, True):
        name = path.relative_to(source).as_posix()
        try:
            if error:
                raise ValueError(error)
            with checked(path).open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            with pdf.open(path) as doc:
                if doc.needs_pass or not doc.is_pdf:
                    raise ValueError("unreadable PDF")
                for i in numbers(len(doc)):
                    page = doc[i]
                    if any(t == pdf.PDF_ANNOT_INK for _, t, _ in page.annot_xrefs()):
                        if max(page.rect.width, page.rect.height) <= 1600:
                            matches[fingerprint(page)] = [name, i+1]
                inputs.append((path, name, digest, len(doc)))
        except Exception as exc:
            errors.append([name, str(exc)])
    records = []
    for k, (path, name, digest, total) in enumerate(inputs):
        with pdf.open(checked(path)) as doc:
            for i in numbers(total):
                try:
                    page = doc[i]
                    twin = None
                    if matches and not page.annot_xrefs() and max(page.rect.width, page.rect.height) <= 1600:
                        twin = matches.get(fingerprint(page))
                    original, native, candidate, neutral, stats = isolate(page, template=bool(twin))
                    key = f"d{k+1:02}-p{i+1:04}"
                    destination = folder(workspace, key)
                    if stats["ink_objects"]:
                        group = "ink" if stats["ink_objects"] >= 30 else "sparse"
                    elif stats["curves"]:
                        group = "vector"
                    elif stats["candidate_pixels"]:
                        group = "bitmap" if stats["dense_tiles"] >= 50 else "sparse"
                    elif stats["neutral_pixels"]:
                        group = "neutral"
                    else:
                        group = "empty"
                    combined = ImageChops.darker(native, candidate)
                    if stats["neutral_pixels"]:
                        neutral.save(destination / "neutral.png")
                        if group == "bitmap":
                            combined = ImageChops.darker(combined, neutral)
                    preview = Image.new("RGB", (1204, 800), "#d2dbdf")
                    for j, image in enumerate((original, combined)):
                        tile = ImageOps.contain(image, (600, 800))
                        preview.paste(tile, (604*j+(600-tile.width)//2, (800-tile.height)//2))
                    preview.save(destination / "preview.jpg", quality=93)
                    original.save(destination / "source.png")
                    if stats["native_pixels"]:
                        native.save(destination / "objects.png")
                    if stats["candidate_pixels"]:
                        candidate.save(destination / "candidate.png")
                    records.append(dict(key=key, source=name, pdf_sha256=digest, page=i+1,
                                        total=total, template_for=twin, size=original.size,
                                        group=group, review_required=True, **stats))
                except Exception as exc:
                    errors.append([name, i+1, str(exc)])
    summary = dict(writer_id=source.name, job=job, pages=len(records), failed=len(errors))
    save(workspace / "manifest.json", dict(**summary, method="pdf-layers-v2", reference=ref,
                                           records=records, errors=errors))
    return summary


def run(root):
    output = checked(root / "PROCESSING")
    results = []
    for source in sorted(checked(root / "INPUT").iterdir()):
        try:
            if not checked(source).is_dir() or not re.fullmatch(r"[a-z0-9一-鿿][a-z0-9一-鿿_-]{0,63}", source.name):
                raise ValueError("invalid writer directory")
            results.append(process_writer(source, output))
        except Exception as exc:
            results.append(dict(writer_id=source.name, error=str(exc)))
    return results
