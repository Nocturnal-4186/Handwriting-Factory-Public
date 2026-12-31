"""Bounded PDF sampling for stage two only, with one-based source pages."""
import hashlib

import pymupdf


def sample_numbers(count):
    if count <= 5:
        return list(range(1, count + 1))
    return sorted({1, min(3, count), count // 2 + 1, max(1, count - 1), count})


def samples(path, record, max_pixels):
    with path.open("rb") as stream:
        record["pdf_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    with pymupdf.open(path, filetype="pdf") as doc:
        if not doc.is_pdf or doc.needs_pass or not len(doc):
            raise ValueError("expected a readable, unencrypted PDF")
        record.update(page_count=len(doc), renderer=pymupdf.__version__, long_edge=2000)
        for number in sample_numbers(len(doc)):
            info = {"page": number}
            try:
                page = doc[number - 1]
                zoom = 2000 / max(page.rect.width, page.rect.height)
                matrix = pymupdf.Matrix(zoom, zoom)
                box = (page.rect * matrix).irect
                if box.width * box.height > max_pixels:
                    raise ValueError("render exceeds pixel limit")
                pix = page.get_pixmap(matrix=matrix, annots=True, alpha=False)
                data = pix.tobytes("png")
            except Exception as exc:
                info["error"] = str(exc)
                data = None
            yield info, data
