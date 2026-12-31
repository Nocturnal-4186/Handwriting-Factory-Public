"""Offline stage 3.2 comparison. All image paths stay relative to PROCESSING."""
import json
from urllib.parse import quote


def render(output, results, target):
    pages = []
    for result in results:
        if "job" not in result:
            continue
        root = output / result["writer_id"] / "cleanup" / result["job"]
        doc = json.loads((root / "manifest.json").read_bytes())
        for row in doc["records"]:
            if "excluded" not in row:
                continue
            pages.append(dict(row, writer=doc["writer_id"],
                              url=quote((root / row["key"]).relative_to(output).as_posix())))
    pages.sort(key=lambda p: (0 if "pair" in p else 1 if any(p["excluded"]) else 2))
    payload = json.dumps(pages, ensure_ascii=False).replace("<", r"\u003c")
    with target.open("x", encoding="utf8") as file:
        file.write(PAGE.replace("__DATA__", payload))


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>笔迹分离 · 3.2 复核</title>
<style>
*{box-sizing:border-box}body{background:#eff3f5;color:#183242;margin:0;font:15px/1.55 "Microsoft YaHei",sans-serif}
main{max-width:1600px;margin:auto;padding:16px 3%}header{background:#153343;color:#fff;padding:16px 3%;font-size:21px}
header span{font-size:14px;color:#8be1d0;margin-right:20px}select,button{padding:8px;border:1px solid #bbcdd3;border-radius:5px;background:white;color:#193345;font:inherit;max-width:100%}
button{cursor:pointer}nav{display:flex;gap:8px;flex-wrap:wrap;margin:9px 0}#info{padding:10px 15px;background:#d6ece7;border-left:4px solid #168172;margin:12px 0}
section{display:grid;grid-template-columns:1fr 1fr;gap:10px}article{min-width:0;background:#fff}a{color:#116756;padding:6px 12px;display:block}
.pane{height:68vh;overflow:auto;border-top:1px solid #dce3e6}img{display:block;width:100%}label{display:flex;align-items:center;gap:6px}
</style><header><span>HANDWRITING FACTORY　/　03.2</span>笔迹分离复核</header>
<main><nav><select id="filter" aria-label="分类"></select><select id="page" aria-label="页码"></select>
<button id="prev">上一页</button><button id="next">下一页</button></nav>
<nav><select id="mode" aria-label="对照方式"></select><label>同步放大<input id="zoom" type="range" min="100" max="400" value="100"></label></nav>
<div id="info"></div><section><article><a target="_blank"></a><div class="pane"><img alt="对照输入"></div></article>
<article><a target="_blank"></a><div class="pane"><img alt="处理结果"></div></article></section>
<p>点击列标题查看完整 PNG。仅列出上一阶段有图层的页面。灰度实验输入为彩色笔记转灰度，指标按像素统计，不能代表单字准确率。清理层与移出层可按逐通道最小值还原清理前图像。</p>
</main><script>
const data=__DATA__, el=id=>document.getElementById(id),f=el('filter'),p=el('page'),m=el('mode');
const panes=[...document.querySelectorAll('.pane')],images=[...document.images], links=[...document.querySelectorAll('article a')];
let rows=[],pairs=[];
function draw(){
 const r=rows[p.selectedIndex];if(!r)return;
 const [left,right,la,lb]=pairs[m.selectedIndex];
 [left,right].forEach((name,i)=>{images[i].src=links[i].href=r.url+'/'+name+'.png';links[i].textContent=[la,lb][i]+' ↗';panes[i].scrollTo(0,0)});
 let msg='';
 if(left==='gray'){const s=r.pair[right],pct=(x,y)=>y?(100*x/y).toFixed(3)+'%':'—';
 msg='灰度合成测试　印刷像素移出 '+pct(s.print_removed,r.pair.print_pixels)+'　可见墨迹保留 '+pct(s.ink_kept,r.pair.ink_pixels)+'　两项以独立讲义与原生笔迹层作参考。'}
 else msg=(r.review_only?'仅复核 · 灰黑图或稀疏图形　':'')+'移出像素　'+['重复页脚','规则印刷行','长辅助线','图形'].map((n,i)=>n+' '+r.excluded[i]).join('　')+'　未自动入库';
 el('info').textContent=msg;
}
function select(){const r=rows[p.selectedIndex];pairs=[['before','clean','3.1 合并层','3.2 清理后'],['before','removed','3.1 合并层','移出内容']];
 if(r.pair)pairs.unshift(['gray','paired','模拟黑笔混排','有空白讲义'],['gray','unpaired','模拟黑笔混排','无空白讲义']);
 m.replaceChildren(...pairs.map(x=>new Option(x[2]+' → '+x[3])));draw()}
function filter(){rows=data.filter(r=>f.value==='全部'||(f.value==='灰度实验'&&r.pair)||(f.value==='有移出内容'&&r.excluded.some(Boolean))||r.writer===f.value);
 p.replaceChildren(...rows.map(r=>new Option(r.writer+' · '+r.source+' · '+r.page+' 页')));if(rows.length)select()}
f.replaceChildren(...['全部',...(data.some(r=>r.pair)?['灰度实验']:[]),...(data.some(r=>r.excluded.some(Boolean))?['有移出内容']:[]),...new Set(data.map(r=>r.writer))].map(x=>new Option(x)));
panes.forEach((a,i)=>a.onscroll=()=>{const b=panes[1-i];if(b.scrollTop!==a.scrollTop||b.scrollLeft!==a.scrollLeft)b.scrollTo(a.scrollLeft,a.scrollTop)});
el('zoom').oninput=e=>images.forEach(img=>img.style.width=e.target.value+'%');
function step(k){if(rows.length){p.selectedIndex=(p.selectedIndex+k+rows.length)%rows.length;select()}}
el('prev').onclick=()=>step(-1);el('next').onclick=()=>step(1);f.onchange=filter;p.onchange=select;m.onchange=draw;filter();
</script></html>"""
