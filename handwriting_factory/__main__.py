"""Create the standard local directories without inspecting their contents."""
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXPECTED = {"INPUT", "PROCESSING", "OUTPUT", "ARCHIVE"}


def initialize(root: Path) -> None:
    with (root / "pyproject.toml").open("rb") as file:
        config = tomllib.load(file)["tool"]["handwriting_factory"]
    names = config["directories"]
    if config["offline"] is not True or len(names) != len(EXPECTED) or set(names) != EXPECTED:
        raise ValueError("Expected offline mode and the four standard directories")
    paths = [root / name for name in names]
    for path in paths:
        if path.is_symlink() or path.is_junction() or (path.exists() and not path.is_dir()):
            raise ValueError(f"Unsafe directory: {path}")
    for path in paths:
        path.mkdir(exist_ok=True)


def main():
    import argparse
    import json

    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["init", "ingest", "sample-pdf", "separate", "clean",
                                           "compare-print", "glyphs", "verify-glyphs", "import-review",
                                           "style-trial"],
                        nargs="?", default="init")
    parser.add_argument("--writer", help="writer ID for glyph commands")
    parser.add_argument("--job", help="glyph job to verify")
    parser.add_argument("--decisions", type=Path, help="JSON downloaded from review.html")
    parser.add_argument("--review", help="verified review identifier")
    parser.add_argument("--characters", help="missing characters to synthesize")
    parser.add_argument("--pen-layout", type=Path, help="writer-specific pen fragment layout JSON")
    parser.add_argument("--ink-net", action="store_true", help="use pretrained neural ink renderer")
    parser.add_argument("--gar-font", action="store_true", help="use official GAR-Font with local LoRA")
    args = parser.parse_args()
    trial = args.command == "style-trial"
    if args.gar_font and (not trial or args.pen_layout or args.ink_net):
        parser.error("--gar-font requires style-trial without other models")
    if args.ink_net and (not trial or args.pen_layout):
        parser.error("--ink-net requires style-trial without --pen-layout")
    if args.pen_layout and (not trial or args.characters is not None):
        parser.error("--pen-layout is for holdout-only style-trial")
    if trial and not args.review:
        parser.error("style-trial requires --review")
    if not trial and (args.review is not None or args.characters is not None):
        parser.error("--review and --characters only apply to style-trial")
    if args.command in ("verify-glyphs", "import-review", "style-trial") and not args.writer:
        parser.error("--writer required")
    if bool(args.job) != (args.command in ("verify-glyphs", "style-trial")):
        parser.error("--job required for verify-glyphs and style-trial only")
    if bool(args.decisions) != (args.command == "import-review"):
        parser.error("--decisions required only for import-review")
    if args.writer is not None and (not args.writer or args.command not in
                                    ("glyphs", "verify-glyphs", "import-review", "style-trial")):
        parser.error("invalid --writer option")
    initialize(ROOT)
    if args.command == "init":
        print("Offline workspace ready")
        return 0
    if args.command == "glyphs":
        from .glyph_job import run
        report = run(ROOT, args.writer)
    elif args.command in ("verify-glyphs", "import-review", "style-trial"):
        from .glyph_job import verify_job
        from .glyph_library import import_review
        try:
            if trial:
                from .style_trial import run
                report = [run(ROOT, args.writer, args.job, args.review, args.characters, args.pen_layout, args.ink_net, args.gar_font)]
            elif args.command == "verify-glyphs":
                _, doc = verify_job(ROOT, args.writer, args.job)
                report = [dict(writer_id=args.writer, job=args.job, verified=len(doc["records"]))]
            else:
                report = [import_review(ROOT, args.writer, args.decisions)]
        except (ValueError, OSError, KeyError, TypeError, AttributeError) as exc:
            report = [dict(writer_id=args.writer, error=str(exc))]
    elif args.command == "compare-print":
        from uuid import uuid4
        from .print_check import run
        from .print_review import render
        report = run(ROOT)
        output = ROOT / "PROCESSING"
        target = output / f"print-check-{uuid4().hex}.html"
        render(output, report, target)
        if target.exists():
            print(target)
    elif args.command == "clean":
        from uuid import uuid4
        from .clean_job import run
        from .cleanup_review import render
        report = run(ROOT)
        if any("job" in item for item in report):
            output = ROOT / "PROCESSING"
            target = output / f"cleanup-{uuid4().hex}.html"
            render(output, report, target)
            print(target)
    elif args.command == "separate":
        from uuid import uuid4
        from .separate_job import run
        from .review import render
        report = run(ROOT)
        output = ROOT / "PROCESSING"
        manifests = [output / item["writer_id"] / "separation" / item["job"] / "manifest.json"
                     for item in report if "job" in item]
        if manifests:
            target = output / f"separation-{uuid4().hex}.html"
            render(output, manifests, target)
            print(target)
    else:
        from .factory import ingest
        report = ingest(ROOT, pdf_sample=args.command == "sample-pdf")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(any(item.get("error") or item.get("failed") for item in report))


if __name__ == "__main__":
    raise SystemExit(main())
