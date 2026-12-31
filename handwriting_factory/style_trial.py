"""Offline paired-template baseline. No external reference paths or model loading."""
import io
import json
from html import escape
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from .factory import checked, folder, read, save
from .glyph_job import authorize, identifier, sha
from .glyph_library import ReviewedGlyphs
from .style_evaluation import write_evaluation

VERSION = "template-style-v1"
IDENTITY = (0, 0, 100)
PARAMS = [(s, b, w) for s in (0, -10, 10, -20, 20)
          for b in (0, -1, 1, 2) for w in (100, 90, 110)]


def permission(root, writer, job, review=None, characters=None, ink_net=False, gar_font=False):
    workspace, _ = authorize(root, writer, identifier(job))
    auth = json.loads(read(root / "INPUT" / writer / "authorization.json", 16384))
    if (auth.get("revoked", False) is False and (not characters or ink_net or gar_font) and review
            and not {"train", "generate", "train_reference", "generate_reference"} & auth.keys()):
        path = workspace / ("ink-permission.json" if ink_net else "holdout-permission.json")
        if gar_font:
            path = workspace / "pretrained-permission.json"
        if path.exists():
            auth = json.loads(read(path, 16384))
            if gar_font and auth.get("scope") != "local-pretrained":
                raise ValueError("invalid pretrained scope")
            if ink_net and auth.get("characters") != (characters or ""):
                raise ValueError("ink permission does not match requested characters")
            if (auth.get("writer_id"), auth.get("job"), auth.get("review")) != (
                    writer, job, identifier(review)):
                raise ValueError("holdout permission does not match writer, job and review")
    for key in ("train", "generate"):
        ref = auth.get(key + "_reference")
        if (auth.get("revoked", False) is not False or auth.get(key) is not True
                or not isinstance(ref, str) or not ref.strip()):
            raise ValueError("missing or revoked permission: " + key)
    return workspace, auth["train_reference"], auth["generate_reference"]


def normalize(data):
    with Image.open(io.BytesIO(data)) as im:
        if im.format != "PNG" or im.width * im.height > 4_000_000:
            raise ValueError("expected PNG up to 4 megapixels")
        rgba = im.convert("RGBA")
        white = Image.new("RGBA", im.size, "white")
        white.alpha_composite(rgba)
        ink = Image.fromarray(255 - np.asarray(white)[:, :, :3].min(axis=2))
    box = ink.point(lambda x: 255 if x >= 32 else 0).getbbox()
    if not box:
        raise ValueError("empty glyph")
    crop = ink.crop(box)
    scale = 64 / max(crop.size)
    size = tuple(max(1, round(x * scale)) for x in crop.size)
    canvas = Image.new("L", (96, 96))
    canvas.paste(crop.resize(size, Image.Resampling.LANCZOS), tuple((96-x)//2 for x in size))
    result = canvas.point(lambda x: 255 if x >= 32 else 0)
    if not result.getbbox():
        raise ValueError("no ink after normalization")
    return result


def transform(mask, params):
    shear, bold, width = params
    a, b = 100 / width, shear / width
    out = mask.transform(mask.size, Image.Transform.AFFINE, (a, b, 48*(1-a-b), 0, 1, 0))
    if bold:
        op = ImageFilter.MaxFilter if bold > 0 else ImageFilter.MinFilter
        out = out.filter(op(2*abs(bold)+1))
    return out


def dice(left, right):
    a, b = np.asarray(left) > 0, np.asarray(right) > 0
    return float(2 * (a & b).sum() / max(1, a.sum() + b.sum()))


def fit(pairs):
    # Equal weight per character, including when several captures are available.
    def score(params):
        return fmean(fmean(dice(candidate, sample) for sample in samples)
                     for template, samples in pairs
                     for candidate in [transform(template, params)])
    best = max(PARAMS, key=score)
    return best, score(best)


def preview(stage, name, mask):
    path = stage / name
    ImageOps.invert(mask).save(path)
    return sha(path.read_bytes())


def run(root, writer, job, review, characters=None, pen_layout=None, ink_net=False, gar_font=False):
    if gar_font and (ink_net or pen_layout is not None):
        raise ValueError("select one model")
    if ink_net and pen_layout is not None:
        raise ValueError("ink model does not accept manual layouts")
    rights = permission(root, writer, job, review, characters, ink_net, gar_font)
    workspace, train_ref, generate_ref = rights
    store = ReviewedGlyphs(root, writer, job, identifier(review))
    targets = list(dict.fromkeys(characters or ""))
    if characters == "" or len(targets) > 256 or any(
            not c.isprintable() or c.isspace() or store.find(c) for c in targets):
        raise ValueError("request 1-256 missing printable characters only")
    models = checked(root / "models")
    if ink_net or gar_font:
        from PIL import ImageFont, ImageDraw
        INK_VERSION = "ink-net-v1"
        font_bytes = read(checked(models / INK_VERSION) / "content.ttf", 32000000)
        font = ImageFont.truetype(io.BytesIO(font_bytes), 160)
        if ink_net:
            from .ink_net import VERSION as INK_VERSION, generate, render
            structure_bytes = read(models / INK_VERSION / "structure.ttf", 32000000)
            structure = ImageFont.truetype(io.BytesIO(structure_bytes), 160)
        outlines = {}
    else:
        templates = checked(models / "templates")
    hashes = {}

    def template(c):
        if ink_net or gar_font:
            if ink_net:
                outlines[c] = render(structure, c)
            page = Image.new("L", (220,220), 255)
            ImageDraw.Draw(page).text((110,110), c, 0, font=font, anchor="mm")
            buffer = io.BytesIO()
            page.save(buffer, "PNG")
            mask = normalize(buffer.getvalue())
            hashes[c] = sha(mask.tobytes())
            return mask
        data = read(templates / f"{ord(c):04X}.png", 8_000_000)
        hashes[c] = sha(data)
        return normalize(data)

    pairs, ids, owners, skipped = {}, {}, {}, []
    for c in store.characters():
        try:
            base = template(c)
        except FileNotFoundError:
            skipped.append(c)
            continue
        samples, ids[c] = [], []
        for row in store.find(c):
            if (row["writer_id"] != writer or row["origin"] != "captured"
                    or row["review"] != "accepted" or row["character"] != c):
                raise ValueError("untrusted training sample")
            data = read(store.directory / row["image"], 32_000_000)
            if sha(data) != row["image_sha256"]:
                raise ValueError("changed sample")
            sample = normalize(data)
            if owners.setdefault(sha(sample.tobytes()), c) != c:
                raise ValueError("same normalized image assigned to different characters")
            samples.append(sample)
            ids[c].append(row["glyph_id"])
        pairs[c] = base, samples
    if len(pairs) < 3:
        raise ValueError("need at least three distinct confirmed characters with templates")
    ordered = sorted(pairs, key=lambda c: sha(c.encode()))
    holdout = ordered[:max(1, len(ordered)//5)]
    train = ordered[len(holdout):]
    requested = {c: template(c) for c in targets}
    params, score = fit([pairs[c] for c in train])
    model, extra, outputs = VERSION, {}, {}
    if ink_net:
        model = INK_VERSION
        queries = {c: outlines[c] for c in holdout + targets}
        refs = {c: (outlines[c], pairs[c][1]) for c in train}
        outputs, adapter = generate(root, refs, queries)
        extra = dict(adapter=adapter, content_font_sha256=sha(font_bytes),
                     structure_font_sha256=sha(structure_bytes), brush_steps=36,
                     outlines={c: sha(im.tobytes()) for c,im in outlines.items()},
                     baseline_model=VERSION, evaluation="development")
    if gar_font:
        from . import gar_font as gar
        model = gar.VERSION
        refs = {c: pairs[c][1][0] for c in train[:12]}
        queries = {c: pairs[c][0] for c in holdout}
        outputs, adapter, variants, bases = gar.generate(root, font_bytes, refs, {**queries, **requested})
        extra = dict(adapter=adapter, content_font_sha256=sha(font_bytes),
                     reference_ids={c:ids[c][0] for c in refs},
                     baseline_model=VERSION, evaluation="development")
    if pen_layout is not None:
        from .pen_trace import compose
        recipe = json.loads(read(pen_layout, 256_000))
        if (targets or recipe["writer_id"] != writer or recipe["job"] != job
                or recipe["review"] != review or set(recipe["layout"]) != set(holdout)):
            raise ValueError("pen layout does not match this holdout experiment")
        training = {c: pairs[c][1][0] for c in train}
        for donor, _ in recipe["parts"].values():
            if donor not in training:
                raise ValueError("unknown training donor: " + donor)
        outputs = {c: compose(training, recipe["parts"], recipe["layout"][c]) for c in holdout}
        model = "pen-trace-v1"
        extra = dict(recipe=recipe, donor_ids={name: ids[c][0] for name, (c, _) in recipe["parts"].items()},
                     baseline_model=VERSION, evaluation="development")
    token = uuid4().hex
    parent = folder(workspace, "style-trials")
    dest = parent / token
    rows, checks, records = [], [], []
    with TemporaryDirectory(dir=parent) as tmp:
        stage = folder(Path(tmp), "result")
        for c in holdout + targets:
            test = c in holdout
            base = pairs[c][0] if test else requested[c]
            baseline = transform(base, params)
            result = outputs[c] if outputs else baseline
            prefix = f"{ord(c):04X}"
            base_hash = preview(stage, prefix + "-base.png", base)
            if ink_net:
                preview(stage, prefix + "-structure.png", outlines[c])
            if gar_font:
                selected = adapter["selected"][c]
                size = 60 if selected == "direct" else int(selected[-2:])
                preview(stage, prefix + "-structure.png", bases[size][c])
                adapter.setdefault("raw", {})[c] = {
                    k:preview(stage, prefix + "-" + k + ".png", v[c]) for k,v in variants.items()}
                extra.setdefault("outlines", {})[c] = sha(bases[size][c].tobytes())
            filename = prefix + ".png"
            digest = preview(stage, filename, result)
            flags = []
            if gar_font:
                recog = adapter["scores"][c][selected]
                if recog["text"] != c or recog["confidence"] < .8:
                    flags.append("check_character")
            if not result.getbbox():
                raise ValueError("empty generated glyph: " + c)
            if sha(result.tobytes()) in owners:
                flags.append("duplicate")
            owners[sha(result.tobytes())] = c
            if dice(base, result) < .55:
                flags.append("large_change")
            note, reference = "缺字，无实采对照", "—"
            if test:
                samples = pairs[c][1]
                before, after = [fmean(dice(x, y) for y in samples) for x in (base, result)]
                captures = []
                for i, sample in enumerate(samples):
                    name = prefix + ("-real.png" if not i else f"-real-{i}.png")
                    captures.append(dict(image=name, image_sha256=preview(stage, name, sample),
                                         glyph_id=ids[c][i]))
                checks.append(dict(character=c, before=before, after=after,
                                   base_sha256=base_hash, captures=captures))
                if outputs:
                    checks[-1].update(
                        baseline=fmean(dice(baseline, s) for s in samples),
                        baseline_sha256=preview(stage, prefix+"-old.png", baseline))
                note = f"留出字 Dice {before:.3f} → {after:.3f}"
                reference = f'<img src="{prefix}-real.png">'
            records.append(dict(writer_id=writer, character=c, origin="generated",
                                purpose="validation" if test else "missing", review="pending",
                                confidence=None, image=filename, image_sha256=digest, flags=flags,
                                evidence=dict(model=model, trial=token, seed=0,
                                              **(dict(references="donor_ids") if pen_layout is not None else
                                                 dict(template_sha256=extra["outlines"][c] if ink_net or gar_font else hashes[c],
                                                      references="reference_ids" if gar_font else "training_ids")))))
            rows.append(f'<tr><td>{escape(c)}</td><td><img src="{prefix}-base.png"></td>'
                        f'<td><img src="{filename}"></td><td>{reference}</td>'
                        f'<td>{note} {" ".join(flags)}</td></tr>')
        save(stage / "manifest.json", dict(
            writer_id=writer, job=job, review=review, trial=token, model=model, **extra,
            train_reference=train_ref, generate_reference=generate_ref,
            training_ids={c: ids[c] for c in train}, validation_ids={c: ids[c] for c in holdout},
            skipped=skipped, templates=hashes, validation=checks, records=records,
            **{("baseline_parameters" if outputs else "parameters"): dict(zip(("shear", "bold", "width"), params)),
               ("baseline_training_dice" if outputs else "training_dice"): score}))
        if ink_net or gar_font:
            from .ink_report import comparison
            comparison(stage, pairs, list(refs) if gar_font else train)
        elif outputs:
            from .pen_trace import comparison
            comparison(stage)
        write_evaluation(stage)
        html = """<!doctype html><meta charset=utf-8><title>补字复核</title>
<style>body{font:16px system-ui;margin:3em;color:#17314a}td,th{padding:10px 18px;
border-bottom:1px solid #cad6df;text-align:left}th{position:sticky;top:0;background:#eaf3f6}</style>
<h1>补字复核 · 全部待审</h1><a href="evaluation.html">进入留出字评估 · 查看全部实采样本</a>
<p>本页留出字只展示首个实采样本，分数取全部样本均值。</p>
<table><tr><th>字</th><th>模板</th><th>生成</th><th>实采</th><th>检查</th></tr>"""
        if outputs:
            html = html.replace("<table>", '<p><a href="compare.html">查看笔迹来源及新旧对照</a></p><table>')
        (stage / "review.html").write_text(html + "".join(rows) + "</table>", encoding="utf8")
        if permission(root, writer, job, review, characters, ink_net, gar_font) != rights:
            raise ValueError("permissions changed")
        stage.rename(dest)
    return dict(writer_id=writer, trial=token, training=len(train), validation=len(holdout),
                before=fmean(x["before"] for x in checks), after=fmean(x["after"] for x in checks),
                generated=len(targets), skipped=len(skipped), path=str(dest / "review.html"))
