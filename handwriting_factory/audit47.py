"""Fit a writer-wide correction on known characters and audit unseen glyphs."""
import json
import re
from itertools import product
from uuid import uuid4

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .factory import checked, folder, read
from .screen45 import groups
from .sdt_samples import coverage, fit, raster, sha
from .sdt_trial import DIGEST, connected, engine, index_data, select
from .study45 import source


def transform(paths, params):
    width, slant, rise = params
    matrix = np.array([[width, slant], [rise, 1.]])
    return [np.asarray(p) @ matrix.T for p in paths]


def metrics(img, ref):
    def density(a):
        counts = cv.resize((255-a).astype('f'), (4, 4), interpolation=cv.INTER_AREA)
        return counts / max(1., counts.sum())
    return np.array([coverage(img, ref), abs(connected(img)-connected(ref)),
                     .5*np.abs(density(img)-density(ref)).sum()])


def search(outputs, samples):
    pairs = [(r['paths'], [np.asarray(s['sample'], np.uint8) for s in samples
                           if s['char'] == c]) for c, r in outputs.items()]
    if not pairs or any(not refs for _, refs in pairs):
        raise ValueError('calibration requires training characters only')
    scores = []
    for params in product((1., .90, 1.10, 1.20), (0., -.12, .12, -.24), (0., -.08, .08)):
        values = []
        for paths, refs in pairs:
            img = raster(transform(paths, params), 2.4)
            values.append(np.mean([metrics(img, ref) for ref in refs], axis=0))
        a, b, c = np.mean(values, axis=0)
        scores.append((float(a-.18*b-.4*c), params))
    return sorted(scores, key=lambda x: -x[0])


def validate(labels, seen, outputs):
    if not labels or set(labels) & set(seen) or not set(labels) <= set(outputs):
        raise ValueError('missing output or previously seen character')
    for c, (line, lo, hi) in labels.items():
        if not re.fullmatch('[一-鿿]', c) or not re.fullmatch('[1-9][0-9]*-[0-9]+', line) or not 0 <= lo < hi:
            raise ValueError('invalid annotation')


def guarded(char, paths, params, ocr):
    # Prefer the fitted geometry, then the unchanged glyph. Only retry failures.
    identity = (1., 0., 0.)
    for candidate in [params, identity, *product((1.1, .9, .8, 1.2), (0., -.1, .1), (0., .08))]:
        curves = transform(paths, candidate)
        img = raster(curves, 2.4)
        tokens = ocr(255-img)
        if len(tokens) == 1 and tokens[0][0] == char and tokens[0][1] >= .75:
            return curves, img, candidate, True
    curves = transform(paths, identity)
    return curves, raster(curves, 2.4), identity, False


def retry(train, table, directory, hashes, ocr):
    import torch
    from .sdt_trial import DEVICE, bank, batch, fixed_groups, infer, load
    torch.set_num_threads(4)
    model = load()
    refs = fixed_groups(train, 12)[3:]
    style = bank(train, 'raw')

    def generate(char):
        for step, bias in [(6, 2.), (12, 2.3), (18, 1.3)]:
            file = checked(directory/f'step{step}.pt')
            if sha(file.read_bytes()) != hashes[str(step)]:
                raise ValueError('checkpoint changed')
            state = torch.load(file, map_location=DEVICE, weights_only=True)
            if model.load_state_dict(state, strict=False).unexpected_keys:
                raise ValueError('unexpected parameters')
            model.lift_bias = bias
            item = infer(model, style, refs, batch([table[char]]), char, ocr)[char]
            if item['confidence'] >= .75:
                return item['paths'], dict(step=step, bias=bias, groups=refs, style='raw')
        return None
    return generate


def run(writer, calibration, trial):
    root, rows, cfg, table = index_data(writer)
    train = select(rows)
    work = checked(root.parent/'eval47')
    inputs = {}

    def load_result(name):
        if not re.fullmatch('[0-9a-f]{32}', name):
            raise ValueError('invalid trial')
        raw = read(checked(root/name)/'results.json', 10000000)
        data = json.loads(raw)
        if data['writer'] != writer or data['base'] != DIGEST or data['origin'] != 'generated':
            raise ValueError('invalid provenance')
        inputs[name] = sha(raw)
        return data

    known, new = map(load_result, (calibration, trial))
    parent = known['source_trial']
    if not re.fullmatch('[0-9a-f]{32}', parent) or parent != new['source_trial'] or known['hashes'] != new['hashes']:
        raise ValueError('different training runs')
    training = json.loads(read(checked(root/parent)/'training.json', 1000000))
    if training['writer'] != writer or training['samples'] != [s['key'] for s in train]:
        raise ValueError('training changed')
    scores = search(known['personal_outputs'], train)
    params = scores[0][1]
    labels = json.loads(read(work/'holdout.json', 32000))
    validate(labels, {r['char'] for r in rows} | set(cfg['dev']+cfg['test']), new['personal_outputs'])
    base, doc = source(writer)
    excluded = set(json.loads(read(base/'exclude.json', 200000))) | set(cfg['reject'])
    ocr = engine()
    regenerate = None
    results = {}
    sheet = Image.new('L', (800, 52+104*((len(labels)+1)//2)), 255)
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype('simhei.ttf', 16)
    for x in (0,400):
        draw.text((x+14,14), '字/页     原笔迹    基础     个人    校正', font=font, fill=0)
    for i, (char, (stem, lo, hi)) in enumerate(labels.items()):
        page, k = map(int, stem.split('-'))
        line = next(v[2] for j,v in enumerate(groups(doc[page-1])) if j == k)
        raw = read(checked(base/'red')/(stem+'.png'), 1000000)
        if hi > line.shape[1] or not np.array_equal(255-line, cv.imdecode(np.frombuffer(raw,np.uint8),0)):
            raise ValueError('source changed')
        crop = line[:,lo:hi]
        x,y,w,h = cv.boundingRect(crop)
        if not w or sha(crop[y:y+h,x:x+w].tobytes()) in excluded:
            raise ValueError('empty or excluded crop '+char)
        ref = fit(255-crop)
        personal = new['personal_outputs'][char]
        paths, final, applied, passed = guarded(char, personal['paths'], params, ocr)
        extra = None
        if not passed:
            if regenerate is None:
                regenerate = retry(train, table, checked(root/parent), new['hashes'], ocr)
            alternative = regenerate(char)
            if alternative:
                curves, extra = alternative
                paths, final, applied, passed = guarded(char, curves, params, ocr)
        imgs = [np.asarray(data[char]['img'],np.uint8) for data in
                (new['base_outputs'],new['personal_outputs'])] + [final]
        texts = [''.join(a for a,_ in ocr(255-img)) for img in imgs]
        results[char] = dict(source=[stem,lo,hi], line_sha256=sha(raw), ocr=texts,
                             metrics=[metrics(img,ref).tolist() for img in imgs],
                             retry=extra, applied=applied, passed=passed, paths=[p.tolist() for p in paths])
        a,b = i%2*400, 52+i//2*104
        draw.text((a+12,b+12), f'{char}\n{page}', font=font, fill=0)
        for j,img in enumerate([ref]+imgs):
            sheet.paste(Image.fromarray(img).resize((80,80)),(a+52+j*86,b))
    doc.close()
    summary = dict(mean=np.mean([r['metrics'] for r in results.values()],axis=0).tolist(),
                   correct=[sum(c==r['ocr'][j] for c,r in results.items()) for j in range(3)])
    dest = folder(work, uuid4().hex)
    sheet.save(dest/'compare.png')
    report = dict(writer=writer,origin='generated',review='pending',inputs=inputs,
                  calibration=scores,summary=summary,results=results,
                  versions=['base','personal','corrected'],metrics=['coverage','connectivity_gap','density_gap'])
    (dest/'results.json').write_text(json.dumps(report,ensure_ascii=False),encoding='utf8')
    print(dest, summary, scores[:2])


if __name__ == '__main__':
    import sys
    run(*sys.argv[1:])
