"""Writer-local neural generation contact sheet."""
import json
from html import escape
from PIL import Image, ImageOps


def comparison(stage, pairs, train):
    doc = json.loads((stage / "manifest.json").read_bytes())
    page = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width">
<title>笔迹实验 · 4.3</title><style>
body{max-width:920px;margin:auto;padding:24px;background:#f5f3ed;color:#193e40;font:16px/1.6 system-ui}
section{background:white;border-radius:12px;padding:14px;display:grid;grid-template-columns:repeat(6,1fr)}
img{display:block;width:100%;max-width:152px;margin:auto}span{text-align:center;color:#526563}
.row{grid-template-columns:repeat(4,1fr);margin-bottom:8px}a{color:#006b68}
@media(max-width:640px){section{grid-template-columns:repeat(3,1fr)}body{padding:10px}span{font-size:13px}}
</style><small>HANDWRITING FACTORY　 /　 04.3　 ·　 本机实验</small>
<h1>新字试写</h1><p>生成结果全部待审。下方小字标出目标字，点击图片查看结构底稿。</p><section>"""
    gar = doc["model"].startswith("GAR-Font-")
    if gar:
        page = page.replace("4.3", "4.4 · GAR-Font")
    missing = [r for r in doc["records"] if r["purpose"] == "missing"]
    sheet = Image.new("L", (576, 96*((len(missing)+5)//6)), 255)
    for i, row in enumerate(missing):
        c = row["character"]
        page += (f'<span><a href="{ord(c):04X}-structure.png"><img src="{row["image"]}"></a>'
                 f'{escape(c)}</span>')
        with Image.open(stage / row["image"]) as im:
            sheet.paste(im, (96*(i%6),96*(i//6)))
    if missing:
        sheet.save(stage / "sheet.png")
    else:
        page += "本次仅作留出评估"
    page += '</section><h2>参考笔迹</h2><p>每字展示第一份实采。模型按字平均提取风格。</p><section>'
    if gar:
        page = page.replace("模型按字平均提取风格。", "模型用这些字提取风格并微调个人笔迹。")
    for c in train:
        name = f"{ord(c):04X}-ref.png"
        ImageOps.invert(pairs[c][1][0]).save(stage / name)
        page += f'<span><img src="{name}">{escape(c)}</span>'
    page += """</section><h2>留出字对照</h2><p>这些字不参与个人适配。数字表示墨迹重合度，不能代表像不像本人。</p>"""
    for row in doc["validation"]:
        prefix = f'{ord(row["character"]):04X}'
        page += '<section class="row">'
        for title, suffix, key in [("楷体","-base","before"),("旧版","-old","baseline"),
                                   ("神经模型","","after"),("实采","-real",None)]:
            metric = f" {row[key]:.3f}" if key else ""
            page += f'<span>{title}{metric}<img src="{prefix}{suffix}.png"></span>'
        page += "</section>"
    if gar:
        page += """<h2>逐字核对 · 六种候选</h2>
<p>前两列直接推理，后四列微调个人笔迹。数字表示底稿字号。按单字识别、封闭区域和笔画位置自动选字，底部为识别结果和模型分数。请检查误写、连笔及缺点少横。</p>"""
        for row in doc["records"]:
            c = row["character"]
            page += f'<b>{escape(c)}　{escape(" ".join(row["flags"]))}</b><section>'
            for key, label in [("direct","直接 60"),("plain58","直接 58"),("lora60","微调 60"),
                               ("lora58","微调 58"),("lora62","微调 62"),("lora56","微调 56")]:
                mark = "<b style='color:teal'>选中 </b>" if doc["adapter"]["selected"][c] == key else ""
                m = doc["adapter"]["scores"][c][key]
                page += (f'<span>{mark}{label}<img src="{ord(c):04X}-{key}.png">'
                         f'{escape(m["text"] or "未识别")} {m["confidence"]:.2f}</span>')
            page += "</section>"
    page += '<a href="review.html">查看逐字标记</a>　<a href="evaluation.html">评估留出字</a>'
    (stage / "compare.html").write_text(page, encoding="utf8")
