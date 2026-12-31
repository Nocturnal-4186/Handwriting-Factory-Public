"""Versioned decisions keyed by writer, PDF, page, ordered paths and sample digest."""
from collections import Counter
import json
from pathlib import Path
import re

from .audit414 import collect, identity, reasons
from .factory import checked, folder, read, save
from .study411 import digest, load_json, source
from .study412 import verify_crops


def validate_decisions(audit, packet, additional=()):
    if (packet.get('origin') != 'user' or packet.get('audit') != digest(audit)
            or not isinstance(packet.get('decisions'),list) or not packet['decisions']):
        raise ValueError('wrong or empty review')
    records = {r['id']:r for r in [*audit['records'],*additional]}
    choices = {}
    for item in packet['decisions']:
        key = item['id']
        if key in choices or key not in records or item['source'] != records[key]['source']:
            raise ValueError('unknown, changed or duplicate sample')
        if item['action']=='reject' and item.get('char') in (None,''):
            choices[key] = None
        elif item['action']=='confirm' and re.fullmatch('[一-鿿]',item.get('char','')):
            choices[key] = item['char']
        else:
            raise ValueError('expected explicit confirmation of one character or rejection')
    return choices


def classify(records, rows, screened, human):
    if (len(records)!=len(rows) or {r['id'] for r in records}!=set(rows)
            or not set(screened)<=set(rows) or not set(human)<=set(rows)):
        raise ValueError('inventory changed')
    result = []
    for i,r in enumerate(records):
        key = r['id']
        role,row = rows[key]
        if (identity(row)!=key or r['source']!=digest(row) or r['role']!=role
                or row['char']!=r['original'] or row['page']!=r['page']):
            raise ValueError('changed sample')
        flags = reasons(row,r['votes'])
        if key in human:
            char = human[key]
            status = 'user' if char else 'rejected'
        elif key in screened and not flags:
            char,status = row['char'],'screened'
        else:
            char,status = None,'pending'
            if not flags:
                flags = ['原句或裁切存疑']
        result.append(dict(number=i,id=key,source=r['source'],role=role,original=row['char'],
                           char=char,status=status,flags=flags,page=row['page']))
    return result


def inventory(writer, packet=None):
    root,doc = source(writer)
    doc.close()
    work = checked(root.parent/'eval414')
    policy = load_json(work,'review-required.json')
    trial = policy['trial']
    if not re.fullmatch('[0-9a-f]{32}',trial) or writer!=policy['writer']:
        raise ValueError('wrong writer or experiment')
    dest = checked(work/trial)
    audit = load_json(dest,'audit.json')
    confirmed = load_json(dest,'confirmed.json')
    screened = load_json(dest,'screened.json')
    if (digest(audit)!=policy['audit'] or audit['trial']!=trial or audit['writer']!=writer
            or audit['pdf']!=checked(root/'source.sha256').read_text()
            or digest(confirmed)!=policy['confirmed'] or digest(screened)!=policy['screened']
            or screened['audit']!=policy['audit'] or screened['origin']!='context-screen'):
        raise ValueError('changed audit')
    human = validate_decisions(audit,confirmed)
    _,rows = collect(writer,trial)
    additional = []
    for i,path in enumerate(sorted(folder(dest,'incoming').glob('*.json'))):
        batch = load_json(path.parent,path.name)
        if (path.stem!=f"{i:06d}-"+digest(batch) or batch['audit']!=policy['audit']
                or batch['writer']!=writer):
            raise ValueError('wrong incoming batch')
        check_paths(rows,batch['samples'])
        for row in batch['samples']:
            rows[identity(row)] = ('train',row)
        additional.extend(batch['records'])
    reviews = folder(dest,'reviews')
    for path in sorted(reviews.glob('*.json')):
        past = load_json(reviews,path.name)
        if path.stem!=digest(past):
            raise ValueError('damaged review')
        changes = validate_decisions(audit,past,additional)
        if set(changes)&set(human):
            raise ValueError('conflicting review')
        human.update(changes)
    if packet is not None:
        changes = validate_decisions(audit,packet,additional)
        for k,v in changes.items():
            if k in human and human[k]!=v:
                raise ValueError('decision already recorded with a different result')
        new = [d for d in packet['decisions'] if d['id'] not in human]
        human.update(changes)
    combined = [*audit['records'],*additional]
    records = classify(combined,rows,set(screened['ids']),human)
    if packet is not None and new:
        update = dict(origin='user',audit=digest(audit),decisions=new)
        save(reviews/(digest(update)+'.json'),update)
    return dest,dict(audit,records=combined),records,rows


def check_paths(rows, incoming):
    used = {(r['page'],k) for _,r in rows.values() for k in r['paths']}
    if not 1<=len(incoming)<=150:
        raise ValueError('expected 1 to 150 candidates')
    for row in incoming:
        page,keys = row['page'],row['paths']
        if (type(page)!=int or page<1 or not re.fullmatch('[一-鿿]',row['char'])
                or not keys or any(type(k)!=int or k<0 for k in keys)
                or keys!=sorted(set(keys))):
            raise ValueError('invalid candidate')
        paths = {(page,k) for k in keys}
        if used & paths:
            raise ValueError('reused source path')
        used.update(paths)


def propose(writer, entries):
    """New samples are always pending, including confident OCR matches."""
    from .audit414 import inspect_rows
    from .study411 import extracts
    dest, _, _, rows = inventory(writer)
    check_paths(rows,[dict(char=c,page=p,paths=k) for c,p,k in entries])
    with source(writer)[1] as doc:
        samples = extracts(doc,entries)
    verify_crops([r for _,r in rows.values()],samples)
    items = {identity(r):('train',r) for r in samples}
    batch = dict(writer=writer,audit=digest(load_json(dest,'audit.json')),
                 samples=samples,records=inspect_rows(writer,dest,items))
    directory = checked(dest/'incoming')
    number = len(list(directory.glob('*.json')))
    save(directory/(f'{number:06d}-'+digest(batch)+'.json'),batch)


def split(records, rows):
    # Corrected labels are regression cases, never a new blind test. Reserve
    # every matching character and page before building the clean reference bank.
    targets = [r for r in records if r['status']=='user' and r['char']!=r['original']]
    blocked_chars = {r['char'] for r in targets}
    blocked_pages = {r['page'] for r in targets}
    training = [r for r in records if r['status'] in ('screened','user')
                and r['role']=='train' and r['char'] not in blocked_chars
                and r['page'] not in blocked_pages]
    def resolve(group):
        return [dict(rows[r['id']][1], char=r['char'], role='train' if group is training
                     else 'recheck', decision=r['status'], source_id=r['id']) for r in group]
    train, refs = resolve(training),resolve(targets)
    if not refs or len({r['char'] for r in train})<16:
        raise ValueError('not enough reviewed references')
    verify_crops(train,refs)
    return train,refs


def snapshot(writer, packet=None):
    dest,audit,records,rows = inventory(writer,packet)
    state = dict(writer=writer,audit=digest(audit),records=records)
    key = digest(state)
    path = folder(folder(dest,'snapshots'),key)
    if (path/'labels.json').exists():
        if digest(load_json(path,'labels.json'))!=key:
            raise ValueError('damaged snapshot')
    else:
        save(path/'labels.json',state)
    print('snapshot',key,dict(Counter(r['status'] for r in records)),flush=True)
    return path,records,rows


if __name__ == '__main__':
    import sys
    if len(sys.argv)==4 and sys.argv[2]=='propose':
        propose(sys.argv[1],json.loads(read(Path(sys.argv[3]),2000000)))
        sys.exit(0)
    if len(sys.argv) not in (2,3):
        raise ValueError('expected writer and optional review file')
    payload = json.loads(read(Path(sys.argv[2]),2000000)) if len(sys.argv)==3 else None
    snapshot(sys.argv[1],payload)
