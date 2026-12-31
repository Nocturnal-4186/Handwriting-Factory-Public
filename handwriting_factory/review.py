"""Render a static, local cross-writer review without copying the source images."""
import json
from html import escape
from pathlib import Path
from urllib.parse import quote

LABELS = {"ink": "原生墨迹", "vector": "矢量候选", "bitmap": "图片候选",
          "sparse": "稀疏标记与图表", "neutral": "仅灰黑层", "empty": "无候选"}


def render(output: Path, manifests: list[Path], target: Path):
    reports = [json.loads(path.read_bytes()) for path in manifests]
    total = sum(len(d["records"]) for d in reports)
    with target.open("x", encoding="utf8") as f:
        f.write("""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>笔迹分离复核 · Handwriting Factory</title>
<style>
body{background:#edf1f4;color:#183042;font:16px/1.6 'Microsoft YaHei',sans-serif;margin:auto;max-width:1180px;padding:16px}
h1{font-size:clamp(24px,4vw,38px);margin:10px 0}small{color:#17675d;letter-spacing:2px}
nav{position:sticky;top:0;background:#143449;color:white;padding:10px;border-radius:10px}
select,a{font:inherit;padding:5px 10px;color:#08675f;border:0;border-radius:5px;margin:3px}
article{background:white;padding:14px;margin:18px 0;border-radius:12px}
b{color:#0e796c}img{width:100%;display:block;margin:10px 0}p{margin:6px 0}
</style><small>HANDWRITING FACTORY　/　03</small><h1>印刷与手写分离复核</h1>""")
        f.write(f"<p>{total} 页 · 左侧原页，右侧分离预览。点击下方链接查看原始分辨率。</p>")
        f.write("""<p>原生墨迹可能包含圈画。矢量与图片均需复核。图片候选右侧叠加灰黑层，可能混入印刷内容。
仅灰黑层的页面请单独打开灰黑图。无候选不代表没有手写。</p>
<nav><select id="writer" aria-label="人物"><option value="">全部人物</option>""")
        for doc in reports:
            f.write(f'<option>{escape(doc["writer_id"])}</option>')
        f.write('</select><select id="type" aria-label="类型"><option value="">全部类型</option>')
        for key, label in LABELS.items():
            f.write(f'<option value="{key}">{label}</option>')
        f.write('</select> <span id="count"></span></nav>')
        cards = []
        for doc, path in zip(reports, manifests):
            writer = escape(doc["writer_id"])
            for r in doc["records"]:
                group = r["group"]
                directory = path.parent / r["key"]
                url = quote(directory.relative_to(output).as_posix())
                text = f'{writer}　{escape(r["source"])} · 第 {r["page"]} 页'
                links = "".join(f'<a href="{url}/{file}.png">{label}</a>'
                                for file, label in (("source","彩色原页"),("objects","对象层"),
                                                    ("candidate","彩色候选"),("neutral","灰黑复核"))
                                if (directory / (file + ".png")).is_file())
                card = f"""<article data-w="{writer}" data-t="{group}">
<b>{LABELS[group]}</b>　{text}
<img loading="lazy" src="{url}/preview.jpg" alt="{text}左右对照">
{links}</article>"""
                cards.append((list(LABELS).index(group), card))
        for _, card in sorted(cards, key=lambda entry: entry[0]):
            f.write(card)
        f.write("""<script>
const w=document.querySelector('#writer'),t=document.querySelector('#type');
function show(){let n=0;for(const a of document.querySelectorAll('article')){
a.hidden=!!((w.value&&a.dataset.w!==w.value)||(t.value&&a.dataset.t!==t.value));
if(!a.hidden)n++}document.querySelector('#count').textContent=n+' 页'}
w.onchange=t.onchange=show;show()
</script></html>""")
