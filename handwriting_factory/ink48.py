"""Writer-specific stroke geometry, pen transitions and variable ink."""
import json
import re
from uuid import uuid4

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

from .audit47 import metrics, validate
from .factory import checked, folder, read
from .sdt_samples import fit, sha, raster
from .sdt_trial import index_data, select, engine, DIGEST, connected


def dense(paths):
    paths = [np.asarray(p, float) for p in paths]
    xy = np.concatenate(paths)
    center = (xy.min(0)+xy.max(0))/2
    scale = 54/max(np.ptp(xy, axis=0).max(), 1e-6)
    out = []
    for p in paths:
        p = (p-center)*scale+32
        s = np.r_[0, np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum()]
        t = np.linspace(0, s[-1], max(2, round(s[-1])+1))
        out.append(np.column_stack([np.interp(t, s, a) for a in p.T]))
    return out


def unit(x):
    return x/np.maximum(1e-6, np.linalg.norm(x, axis=-1, keepdims=True))


def features(p):
    i = np.arange(len(p))
    left = p[np.maximum(0, i-3)]
    right = p[np.minimum(len(p)-1, i+3)]
    u = unit(right-left)
    turn = (unit(p-left)*unit(right-p)).sum(1)
    return np.column_stack([p/64, u, abs(u), turn, i/(len(p)-1),
                            np.minimum(i, 10), np.minimum(i[::-1], 10),
                            np.full(len(p), len(p))])


def measure(p, sample):
    # Estimate local ink mass across the normal. Robust limits suppress crossings.
    normal = features(p)[:, [3,2]] * [-1,1]
    xy = (p[:,None,:]+normal[:,None,:]*np.arange(-4,4.01,.25)[None,:,None]).astype('f')
    cross = cv.remap(255-sample, xy, None, cv.INTER_LINEAR)
    return cross.sum(1)/1020


def boundary(a, b):
    v = b[0]-a[-1]
    incoming = unit(a[-1]-a[max(0,len(a)-5)])
    outgoing = unit(b[min(4,len(b)-1)]-b[0])
    return [*v, np.linalg.norm(v), incoming@unit(v), outgoing@unit(v),
            incoming@outgoing, *incoming, *outgoing, *a[-1]/64]


def basis(p):
    x,y = ((p-32)/27).T
    return np.column_stack([np.ones(len(x)), x,y,x*y,x*x,y*y,x**3,y**3,x*x*y,y*y*x])


def learn(train, known):
    xs, ys, transitions, labels, maps, offsets, widths = [], [], [], [], [], [], []
    for row in train:
        paths = dense(row['points'])
        sample = np.array(row['sample'], np.uint8)
        mass = np.concatenate([measure(p,sample) for p in paths])
        ok = (mass > .45) & (mass < 5.5)
        if not ok.any():
            continue
        median = np.median(mass[ok])
        widths.append(median)
        xs.extend(np.concatenate([features(p) for p in paths])[ok])
        ys.extend(np.clip(mass[ok]/median,.42,1.65))
        for a,b in zip(paths,paths[1:]):
            transitions.append(boundary(a,b))
            labels.append(0)
        for p in paths:
            for gap in (3,6,9,12):
                for i in range(4,len(p)-gap-4,12):
                    transitions.append(boundary(p[:i+1],p[i+gap:]))
                    labels.append(1)
        # Match generated strokes to nearby real ink of similar orientation.
        src = np.concatenate([features(p) for p in dense(known[row['char']]['paths'])])
        dst = np.concatenate([features(p) for p in paths])
        def embedding(f):
            return np.c_[f[:,:2]*64,f[:,2:4]*3].astype('f')
        dist, idx = cv.batchDistance(embedding(src), embedding(dst), cv.CV_32F, K=1)
        good = dist[:,0] < 10
        maps.extend(basis(src[good,:2]*64))
        offsets.extend((dst[idx[good,0],:2]-src[good,:2])*64)
    m = np.asarray(maps)
    field = np.linalg.solve(m.T@m+10*np.eye(m.shape[1]),m.T@offsets)
    pen = ExtraTreesRegressor(n_estimators=40,min_samples_leaf=18,random_state=48).fit(xs,ys)
    join = ExtraTreesClassifier(n_estimators=60,min_samples_leaf=4,class_weight='balanced',
                                random_state=48).fit(transitions,labels)
    return pen, join, field, float(np.median(widths))


def prepare(paths, model):
    pen, join, field, width = model
    ps = dense(paths)
    weights = pen.predict(np.concatenate([features(p) for p in ps]))
    weights = np.split(weights, np.cumsum(list(map(len,ps)))[:-1])
    edges = [boundary(a,b) for a,b in zip(ps,ps[1:])]
    prob = join.predict_proba(edges)[:,1] if edges else []
    return ps, weights, prob, field, width


def personalize(prep, examples):
    ps, weights, prob, field, width = prep
    candidates = []
    for row in examples:
        if len(row['points']) != len(ps):
            continue
        target = dense(row['points'])
        paired = [np.column_stack([np.interp(np.linspace(0,1,len(p)),
                  np.linspace(0,1,len(t)),axis) for axis in t.T]) for p,t in zip(ps,target)]
        error = np.linalg.norm(np.vstack(paired)-np.vstack(ps),axis=1).mean()
        candidates.append((error,paired,row))
    if not candidates:
        return prep
    error,paired,row = min(candidates,key=lambda x:x[0])
    if error > 7:
        return prep
    sample = np.asarray(row['sample'],np.uint8)
    mass = [measure(p,sample) for p in paired]
    center = max(1.,np.median(np.concatenate(mass)))
    adjusted = [p+.48*np.clip(t-p,-6,6) for p,t in zip(ps,paired)]
    local = [.6*w+.4*np.clip(m/center,.55,1.35) for w,m in zip(weights,mass)]
    return adjusted,local,prob,field,.65*width+.35*np.clip(center,1.6,3.7)


def compose(prepared, setting):
    ps, weights, prob, field, width = prepared
    shift, threshold, contrast = setting
    curves = [p+shift*np.clip(basis(p)@field,-2,2) for p in ps]
    out, links = [], 0
    for i,(p,w) in enumerate(zip(curves,weights)):
        smoothed = np.convolve(np.pad(w,2,mode='edge'),[.1,.2,.4,.2,.1],'valid')
        size = width*np.clip(1+contrast*(smoothed-1),.42,1.32)
        # Reduce pooling where non-adjacent portions of the pen path overlap.
        all_xy = np.vstack(curves)
        distance = cv.batchDistance(p.astype('f'),all_xy.astype('f'),cv.CV_32F,K=min(10,len(all_xy)))[0]
        if distance.shape[1] == 10:
            size *= 1-.2*np.clip((5-distance[:,-1])/2,0,1)
        stroke = np.c_[p,size]
        if i and prob[i-1] >= threshold:
            a, b = out[-1], stroke
            length = np.linalg.norm(a[-1,:2]-b[0,:2])
            if 1.5 < length <= 11:
                start, end = a[-1,:2], b[0,:2]
                u = start+unit(start-a[max(0,len(a)-4),:2])*length*.28
                v = end-unit(b[min(3,len(b)-1),:2]-end)*length*.28
                t = np.linspace(0,1,12)[1:-1,None]
                bridge = (1-t)**3*start+3*t*(1-t)**2*u+3*t*t*(1-t)*v+t**3*end
                thin = (1-t)*a[-1,2]+t*b[0,2]
                out[-1] = np.vstack([a,np.c_[bridge,thin*(1-.57*np.sin(np.pi*t))],b])
                links += 1
                continue
        out.append(stroke)
    return out, links


def paint(strokes, size=64):
    scale = max(6,size//32)
    canvas = np.full((64*scale,64*scale),255,np.uint8)
    for s in strokes:
        xy = s[:,:2]*scale
        radii = s[:,2]*scale/2
        normal = unit(np.diff(xy,axis=0))[:,::-1]*[-1,1]
        a,b = normal*radii[:-1,None], normal*radii[1:,None]
        strips = np.stack([xy[:-1]+a,xy[1:]+b,xy[1:]-b,xy[:-1]-a],1)
        for poly in np.rint(strips).astype(np.int32):
            cv.fillConvexPoly(canvas,poly,0)
        for x,y,r in np.rint(np.c_[xy,radii]).astype(int):
            cv.circle(canvas,(int(x),int(y)),int(r),0,-1)
    return cv.resize(canvas,(size,size),interpolation=cv.INTER_AREA)


def score(img, refs):
    a,b,c = np.mean([metrics(img,r) for r in refs],axis=0)
    return a-.22*b-.40*c


def match(ocr,img,c):
    tokens = ocr(255-img)
    return len(tokens)==1 and tokens[0][0]==c


def run(writer, audit):
    if not re.fullmatch('[a-f0-9]{32}',audit):
        raise ValueError('invalid id')
    root, rows, cfg, _ = index_data(writer)
    train = select(rows)
    work = checked(root.parent/'eval47')
    raw = read(checked(work/audit)/'results.json',10000000)
    prior = json.loads(raw)
    if prior['writer']!=writer or prior['origin']!='generated':
        raise ValueError('wrong writer')
    known = None
    chars = {r['char'] for r in train}
    for name,digest in prior['inputs'].items():
        if not re.fullmatch('[a-f0-9]{32}',name):
            raise ValueError('invalid id')
        src = checked(root/name)
        data = read(src/'results.json',10000000)
        result = json.loads(data)
        if sha(data)!=digest or result['writer']!=writer or result['base']!=DIGEST:
            raise ValueError('source changed')
        if set(result['personal_outputs'])==chars:
            known = result['personal_outputs']
            shortlist = json.loads(read(src/'shortlist.json',10000000))
            parent = result['source_trial']
            if not re.fullmatch('[a-f0-9]{32}',parent):
                raise ValueError('invalid parent')
            meta = json.loads(read(checked(root/parent)/'training.json',1000000))
            if meta['writer']!=writer or meta['samples']!=[r['key'] for r in train]:
                raise ValueError('training changed')
    if not known or set(shortlist)!=chars:
        raise ValueError('missing training outputs')
    unseen = prior['results']
    validate({c:r['source'] for c,r in unseen.items()}, {r['char'] for r in rows}|set(cfg['dev']+cfg['test']), unseen)
    model = learn(train,known)
    ocr = engine()
    refs = {c:[np.asarray(r['sample'],np.uint8) for r in train if r['char']==c] for c in known}
    ready = {c:prepare(v['paths'],model) for c,v in known.items()}
    trials = []
    for shift,limit,contrast,scale in [(0,2,0,.8),(0,2,1,.8),(1,2,1,.8),(1,.9,1,.8),
            (1,.75,1,.8),(1,.6,1,.8),(1.6,.8,1.6,.76),(.6,.85,1.8,.72),
            (1,.85,1.6,.84),(1,.85,1.6,.68),(1,.85,1.6,.95),
            (1,.96,1.6,.78),(1.3,.95,1.5,.8),(.8,.92,1.8,.76),(1,.94,1.4,.82)]:
        setting = (shift,limit,contrast,scale)
        scores,links,correct = [],0,0
        for c,p in ready.items():
            curves,n = compose((*p[:-1],p[-1]*scale),setting[:3])
            img = paint(curves)
            ok = match(ocr,img,c)
            correct += int(ok)
            scores.append(score(img,refs[c])-.12*(not ok))
            links += n
        trials.append(dict(setting=setting,score=float(np.mean(scores)),links=links,correct=correct))
        print(trials[-1],flush=True)
    best = max((t for t in trials if t['setting'][2]>=1.4 and t['setting'][3]<=.84),
               key=lambda t:t['score']-.00045*t['links'])
    shift,limit,contrast,scale = best['setting']
    dest = folder(folder(root.parent,'eval48'),uuid4().hex)
    report = dict(writer=writer, origin='generated', review='pending', audit=audit, audit_sha256=sha(raw),
                  samples=[r['key'] for r in train], trials=trials, chosen=best,
                  field=model[2].tolist(), median_width=model[-1])
    excluded = set(json.loads(read(checked(root.parent/'eval45')/'exclude.json',200000)))|set(cfg['reject'])
    for label,group in [('known',shortlist),('unseen',unseen)]:
        out = {}
        sheet = Image.new('L',(1280,60+150*((len(group)+2)//3)),255)
        draw = ImageDraw.Draw(sheet)
        font = ImageFont.truetype('simhei.ttf',21)
        for x in range(3):
            draw.text((x*425+76,15),'原笔迹     上一版    新版',font=font,fill=0)
        for i,(c,item) in enumerate(group.items()):
            original = prep = prepare(item['paths'],model)
            # The guided decoder already follows the writer's own stroke schedule.
            guided = item.get('method')=='guided'
            if guided:
                prep = personalize(prep,[r for r in train if r['char']==c])
            options = [(0 if guided else shift,2 if guided else limit,contrast),
                       (shift if not guided else 0,2,contrast),(0,2,contrast),(0,2,1)]
            old = raster([np.asarray(p) for p in item['paths']],2.4)
            variants = []
            for j,setting in enumerate(options):
                curves,links = compose((*prep[:-1],prep[-1]*scale),setting)
                img = paint(curves)
                ok = match(ocr,img,c)
                variants.append((ok,curves,links,img,setting))
                if ok and abs(connected(img)-connected(old))<.04:
                    break
            if not any(v[0] and abs(connected(v[3])-connected(old))<.04 for v in variants):
                for width in (2.35,2.6,2.1,2.8,3.0):
                    setting = (0,2,.8)
                    curves,links = compose((*original[:-1],width),setting)
                    img = paint(curves)
                    variants.append((match(ocr,img,c),curves,links,img,setting))
            ok,curves,links,img,setting = min(variants,key=lambda v:
                (not v[0],max(0,abs(connected(v[3])-connected(old))-.04)))
            if label=='unseen':
                stem,lo,hi = item['source']
                line = read(checked(checked(root.parent/'eval45')/'red')/(stem+'.png'),1000000)
                if sha(line)!=item['line_sha256']:
                    raise ValueError('changed crop')
                crop = cv.imdecode(np.frombuffer(line,np.uint8),0)[:,lo:hi]
                x,y,w,h = cv.boundingRect(255-crop)
                if sha((255-crop[y:y+h,x:x+w]).tobytes()) in excluded:
                    raise ValueError('excluded')
                refs[c] = [fit(crop)]
            out[c] = dict(strokes=[s.tolist() for s in curves], setting=setting, links=links,
                          reference=refs[c][0].tolist(),previous=old.tolist(),
                          guided=guided,ocr=[match(ocr,old,c),ok],
                          metrics=[np.mean([metrics(im,r) for r in refs[c]],axis=0).tolist() for im in (old,img)])
            x,y = i%3*425,60+i//3*150
            draw.text((x+12,y+46),c,font=font,fill=0)
            for j,pic in enumerate([refs[c][0],old,paint(curves,128)]):
                sheet.paste(Image.fromarray(pic).resize((124,124)),(x+45+124*j,y))
        sheet.save(dest/(label+'.png'))
        report[label] = out
        print(label,np.mean([r['metrics'] for r in out.values()],axis=0),
              np.sum([r['ocr'] for r in out.values()],axis=0),sum(r['links'] for r in out.values()))
    (dest/'results.json').write_text(json.dumps(report,ensure_ascii=False),encoding='utf8')
    from .ink48_view import export
    export(dest,report)
    print(dest)
    return dest


if __name__=='__main__':
    import sys
    run(*sys.argv[1:])
