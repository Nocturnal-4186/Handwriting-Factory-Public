"""One authorized writer per job. Never deduplicate across writer boundaries."""
import hashlib
import json
import re
import stat
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from .processing import PageProcessor

FILES = ("gray.png", "mask.png", "preview.png")


def checked(path: Path) -> Path:
    info = path.lstat()
    if (stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0)
            & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError("links are forbidden")
    if stat.S_ISREG(info.st_mode) and info.st_nlink > 1:
        raise ValueError("hard links are forbidden")
    return path


def folder(parent: Path, name: str) -> Path:
    path = parent / name
    path.mkdir(exist_ok=True)
    return checked(path)


def read(path: Path, limit: int) -> bytes:
    with checked(path).open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("file exceeds byte limit")
    return data


def save(path: Path, obj: dict) -> None:
    with path.open("x", encoding="utf8") as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2)


def sources(directory, pdf_sample=False):
    for path in sorted(directory.iterdir()):
        try:
            checked(path)
            if path.is_dir():
                yield from sources(path, pdf_sample)
            elif path.suffix.lower() in ({".pdf"} if pdf_sample else {".jpg", ".jpeg", ".png"}):
                yield path, None
        except (OSError, ValueError) as exc:
            yield path, str(exc)


def checksums(directory, processor):
    result = {}
    for name in FILES + getattr(processor, "extra_files", ()):
        with checked(directory / name).open("rb") as stream:
            result[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def prepare(store, writer, digest, data, processor, max_pixels):
    target = store / digest
    identity = dict(writer_id=writer, sha256=digest, pipeline=processor.version)
    if target.exists() or target.is_symlink():
        meta = json.loads(read(checked(target) / "page.json", 65536))
        if (not isinstance(meta, dict) or any(meta.get(k) != v for k, v in identity.items())
                or meta.get("files") != checksums(target, processor)):
            raise ValueError("existing page failed verification")
        if meta["params"]["pixels"] > max_pixels:
            raise ValueError("image dimensions exceed limit")
        review = meta["params"]["review"]
        if type(review) is not bool:
            raise ValueError("invalid review flag")
        return "reused", review
    with TemporaryDirectory(dir=store) as tmp:
        stage = Path(tmp)
        params = processor.process(data, stage, max_pixels)
        save(stage / "page.json", dict(**identity, params=params, files=checksums(stage, processor)))
        stage.rename(target)
    return "created", params["review"]


def run_writer(source, output, processor, limits, pdf_sample=False):
    writer = source.name
    auth = json.loads(read(source / "authorization.json", 16384))
    if (not isinstance(auth, dict) or auth.get("writer_id") != writer
            or auth.get("preprocess") is not True or not isinstance(auth.get("reference"), str)
            or not auth["reference"].strip()):
        raise ValueError("authorization missing or mismatched")
    workspace = folder(output, writer)
    jobs = folder(workspace, "jobs")
    store = folder(folder(workspace, "pages"), processor.version)
    report = dict(writer_id=writer, job_id=uuid4().hex, created=0, reused=0, failed=0, review=0)
    records = []
    def process(row, data):
        row["sha256"] = hashlib.sha256(data).hexdigest()
        status, review = prepare(store, writer, row["sha256"], data, processor, limits["max_pixels"])
        row.update(status=status, review=review)
        report[status] += 1
        report["review"] += int(review)

    for path, error in sources(source, pdf_sample):
        row = {"path": path.relative_to(source).as_posix()}
        records.append(row)
        try:
            if error:
                raise ValueError(error)
            if pdf_sample:
                from .pdf_sample import samples
                row["pages"] = []
                for page, data in samples(path, row, limits["max_pixels"]):
                    row["pages"].append(page)
                    try:
                        if data is None:
                            raise ValueError(page["error"])
                        process(page, data)
                    except Exception as exc:
                        page.update(status="failed", error=str(exc))
                        report["failed"] += 1
                row["status"] = "sampled"
            else:
                process(row, read(path, limits["max_bytes"]))
        except Exception as exc:
            # A decoder failure must not discard other pages in this job.
            row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            report["failed"] += 1
    save(jobs / (report["job_id"] + ".json"),
         dict(**report, authorization=auth["reference"], pipeline=processor.version, pdf_sample=pdf_sample,
              limits=limits, records=records))
    return report


def ingest(root: Path, processor: PageProcessor | None = None, *, pdf_sample=False) -> list[dict]:
    if processor is None:
        from .images import PillowProcessor, PdfProcessor
        processor = PdfProcessor() if pdf_sample else PillowProcessor()
    if not re.fullmatch(r"[a-z0-9_-]+", processor.version):
        raise ValueError("invalid pipeline version")
    settings = tomllib.loads((root / "pyproject.toml").read_text("utf8"))["tool"]["handwriting_factory"]
    limits = settings["importer"]
    if settings["offline"] is not True or any(type(limits[k]) != int or limits[k] <= 0
                                              for k in ("max_bytes", "max_pixels")):
        raise ValueError("invalid importer settings")
    output = checked(root / "PROCESSING")
    results = []
    for source in sorted(checked(root / "INPUT").iterdir()):
        try:
            if not checked(source).is_dir() or not re.fullmatch(r"[a-z0-9一-鿿][a-z0-9一-鿿_-]{0,63}", source.name):
                raise ValueError("expected a writer ID directory")
            results.append(run_writer(source, output, processor, limits, pdf_sample))
        except Exception as exc:
            results.append(dict(writer_id=source.name, error=f"{type(exc).__name__}: {exc}"))
    return results
