"""Scope and inventory for a single local PDF study."""
import hashlib
import json
import re
from pathlib import Path

import pymupdf
from .factory import checked, folder, read


def source(writer):
    if not re.fullmatch("[a-z0-9一-鿿][a-z0-9一-鿿_-]{0,63}", writer):
        raise ValueError("invalid writer")
    base = checked(checked(Path("PROCESSING")) / writer)
    inputs = checked(checked(Path("INPUT")) / writer)
    auth = json.loads(read(base / "local-study.json", 16384))
    original = json.loads(read(inputs / "authorization.json", 16384))
    keys = ("screen", "local_only", "train", "generate", "evaluate")
    if (auth["writer_id"] != writer or auth.get("revoked") is not False
            or not all(auth.get(k) is True for k in keys)
            or not str(auth.get("reference") or "").strip()
            or original.get("writer_id") != writer or original.get("revoked", False) is not False
            or original.get("separate") is not True or original.get("preprocess") is not True
            or any(original.get(k, True) is not True for k in ("glyphs", "train", "generate"))):
        raise ValueError("missing or revoked local study permission")
    path, = inputs.glob("*.pdf")
    data = checked(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != auth["pdf_sha256"]:
        raise ValueError("wrong PDF")
    root = folder(base, "eval45")
    marker = root / "source.sha256"
    if not marker.exists():
        with marker.open("x") as f:
            f.write(auth["pdf_sha256"])
    if checked(marker).read_text() != auth["pdf_sha256"]:
        raise ValueError("workspace belongs to another PDF")
    return root, pymupdf.open(stream=data, filetype="pdf")


def strokes(page):
    for item in page.get_cdrawings():
        c = item.get("fill")
        if (c and len(c) == 3 and c[0] > .65 and max(c[1:]) < .15
                and len(item["items"]) >= 3 and item["items"][0][0] == "c"):
            yield item


if __name__ == "__main__":
    import sys
    root, doc = source(sys.argv[1])
    counts = []
    for page in doc:
        boxes = [s["rect"] for s in strokes(page)]
        counts.append(sum(1 for x,y,r,b in boxes if 1 < max(r-x,b-y) < 18))
    (root / "counts.json").write_text(json.dumps(counts))
