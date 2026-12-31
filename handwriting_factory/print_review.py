"""Local review, with no remote resources or model calls."""
import json
from urllib.parse import quote


def render(output, results, target):
    cases = []
    for item in results:
        if "job" not in item:
            continue
        directory = output / item["writer_id"] / "print-check" / item["job"]
        doc = json.loads((directory/"manifest.json").read_bytes())
        for row in doc["records"]:
            url = quote((directory/row["key"]).relative_to(output).as_posix())
            cases.append(dict(row, writer=item["writer_id"], url=url))
    if not cases:
        return
    cases.sort(key=lambda r: (["black","gray","ink","math","raw"].index(r["kind"]), -r["page"]))
    with target.open("x", encoding="utf8") as f:
        f.write(HTML.replace("__CASES__",json.dumps(cases,ensure_ascii=False).replace("<",r"\u003c")))


HTML = """<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>无底图笔迹分离 · 3.2</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f5f6;color:#183348;font:15px/1.6 "Microsoft YaHei",sans-serif}
header{background:#12334a;color:white;padding:14px 3%;font-size:20px}header small{color:#83e0cc;margin-right:18px}
main{margin:auto;max-width:1680px;padding:12px 3%}nav{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:8px 0}
button,select{font:inherit;color:#13354a;background:white;border:1px solid #cedadc;border-radius:6px;padding:6px 10px;max-width:100%}
button{cursor:pointer}section{display:grid;grid-template-columns:1fr 1fr;gap:10px}article{min-width:0;background:white}
.pane{overflow:auto;height:65vh}a{display:block;color:#126659;padding:8px 12px;border-bottom:1px solid #edf2f4}
img{width:100%;display:block}#stats{background:#daf0ea;border-left:4px solid #198574;padding:10px;margin-bottom:10px}
#totals{font-weight:bold}label{display:flex;align-items:center}
</style><header><small>HANDWRITING FACTORY · 03.2</small>无底图分离对照</header>
<main><div id="totals"></div><nav><select id="kind" aria-label="实验组"></select><select id="sample" aria-label="样本"></select>
<button id="prev">上一页</button><button id="next">下一页</button></nav>
<nav><select id="mode" aria-label="对照方式"><option>旧算法 / 模型辅助</option><option>混排输入 / 模型辅助</option><option>混排输入 / 新增移出层</option></select>
<label>同步放大<input type="range" id="zoom" min="100" max="400" value="100"></label></nav>
<div id="stats"></div><section><article><a target="_blank"></a><div class="pane"><img alt="对照"></div></article>
<article><a target="_blank"></a><div class="pane"><img alt="结果"></div></article></section>
<p>点击列标题查看原分辨率。新增移出层仅显示模型在旧算法之外移出的像素。纯黑叠印使用真实笔画合成，灰度混排由笔记转灰度。仅这两组有可计算的参考层，推理时不使用参考层。小于 12 灰阶的纯黑重叠不计入可见墨迹。指标按像素统计，不代表字形正确率。</p></main>
<script>
const data=__CASES__, by=id=>document.getElementById(id),kind=by("kind"),sample=by("sample"),mode=by("mode");
const titles={black:"纯黑叠印模拟",gray:"灰度混排",ink:"独立手写层",math:"公式复核",raw:"原页转灰度"};
const panes=[...document.querySelectorAll(".pane")],links=[...document.querySelectorAll("a")],images=[...document.images];
let rows=[];
const rate=(x,n)=>n?(100*x/n).toFixed(3)+"%":"—";
function score(s){return "印刷移出 "+rate(s.old_print,s.printed)+" → "+rate(s.new_print,s.printed)+"　墨迹保留 "+rate(s.visible-s.old_loss,s.visible)+" → "+rate(s.visible-s.new_loss,s.visible)}
function draw(){const row=rows[sample.selectedIndex],pair=[["old","new"],["input","new"],["input","delta"]][mode.selectedIndex];
pair.forEach((k,i)=>{links[i].textContent={old:"旧算法",new:"PP-OCRv4 辅助",input:"输入",delta:"新增移出层"}[k]+" ↗";
images[i].src=links[i].href=row.url+"/"+k+".png";panes[i].scrollTo(0,0)});
by("stats").textContent=(row.score?score(row.score):"无逐像素参考，需目视复核")+"　新增移出深色像素 "+row.extra_dark}
function change(){rows=data.filter(r=>r.kind===kind.value);sample.replaceChildren(...rows.map(r=>new Option(r.writer+" · "+r.source+" · 第 "+r.page+" 页")));
let sums={};for(let r of rows)for(let [k,v] of Object.entries(r.score||{}))sums[k]=(sums[k]||0)+v;
by("totals").textContent="本组 "+rows.length+" 页　"+(rows[0].score?score(sums):"无底图 · 人工检查组");draw()}
for(const [key,val] of Object.entries(titles))if(data.some(r=>r.kind===key))kind.add(new Option(val,key));
function step(n){sample.selectedIndex=(sample.selectedIndex+rows.length+n)%rows.length;draw()}
by("prev").onclick=()=>step(-1);by("next").onclick=()=>step(1);
panes.forEach((p,i)=>p.onscroll=()=>{const q=panes[1-i];if(q.scrollTop!==p.scrollTop||q.scrollLeft!==p.scrollLeft)q.scrollTo(p.scrollLeft,p.scrollTop)});
by("zoom").oninput=e=>images.forEach(i=>i.style.width=e.target.value+"%");
kind.onchange=change;mode.onchange=sample.onchange=draw;change();
</script></html>"""
