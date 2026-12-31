"""Self-contained per-writer review UI. Decisions leave the page only as a download."""
import json
from pathlib import Path
from urllib.parse import quote

from PIL import Image, ImageChops

from .factory import checked, read


def _ink_mode(crop):
    red, green, blue = crop.convert("RGB").split()
    low = ImageChops.darker(red, ImageChops.darker(green, blue))
    high = ImageChops.lighter(red, ImageChops.lighter(green, blue))
    colored = sum(ImageChops.subtract(high, low).histogram()[32:])
    ink = sum(low.histogram()[:245])
    return "color" if colored >= max(3, ink * .5) else "gray"


def _png(job: Path, name: str) -> str:
    parts = name.replace("\\", "/").split("/")
    if not name.endswith(".png") or any(
        p in {"", ".", ".."} or ":" in p or p.rstrip(" .") != p for p in parts
    ):
        raise ValueError("expected a relative PNG path")
    file = job
    for part in parts:
        file = checked(file / part)
    if not file.is_file():
        raise ValueError("missing review image")
    return quote("/".join(parts))


def render(job: Path) -> Path:
    doc = json.loads(read(checked(job) / "manifest.json", 128 * 1024 * 1024))
    pages, ids, rows = {}, set(), []
    current, page = None, None
    for row in doc["records"]:
        key = row["evidence"]["key"]
        if not key or "/" in key or "\\" in key or row["glyph_id"] in ids:
            raise ValueError("invalid page key or duplicate glyph ID")
        ids.add(row["glyph_id"])
        if key not in pages:
            pages[key] = _png(job, f"pages/{key}.png")
        item = {k: row[k] for k in ("glyph_id", "character", "category", "confidence", "flags")}
        item["image"] = _png(job, row["image"])
        item["evidence"] = {k: row["evidence"][k] for k in ("page", "source", "box", "key", "line_index")}
        if current != key:
            with Image.open(job / "pages" / (key + ".png")) as src:
                page = src.convert("RGB")
            current = key
        item["ink"] = _ink_mode(page.crop(item["evidence"]["box"]))
        rows.append(item)
    data = dict(writer_id=doc["writer_id"], job=doc["job"], pages=pages, records=rows)
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    target = job / "review.html"
    with target.open("x", encoding="utf8") as stream:
        stream.write(PAGE.replace("__DATA__", payload))
    return target


PAGE = r"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self' file:; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>候选字形复核</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#eff3f5;color:#173348;font:15px/1.55 "Microsoft YaHei",sans-serif}
header,nav,.row{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
header{padding:14px 3%;background:#153343;color:white}header strong{font-size:21px;margin-right:auto}
main{padding:10px 3%;max-width:1700px;margin:auto}nav{margin:6px 0 12px}
button,input,select{font:inherit;color:inherit;background:white;padding:7px 12px;border:1px solid #c4d2da;border-radius:7px}
input{width:9em}button{cursor:pointer}button:disabled{opacity:.5;cursor:default}button:hover:enabled{border-color:#087f74}
#resume{color:#153343}.yes,#download{background:#097469;border-color:#097469;color:white}.no{color:#a53e25}
section{display:grid;grid-template-columns:1fr 1fr;gap:16px}article{min-width:0}
aside{min-width:0;align-self:start;position:sticky;top:12px;background:white;border-radius:10px;padding:16px;overflow-wrap:anywhere}
#grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(96px,1fr));gap:8px;margin-bottom:10px}
#grid button{padding:6px;border:2px solid transparent}#grid img{width:100%;height:66px;display:block;object-fit:contain}
#grid button[aria-current=true]{border-color:#08786c;background:#d8efea}#grid small{display:block}
#preview{width:125px;height:125px;object-fit:contain;border:1px solid #d6dfe5}
#letter{width:3em;font-size:25px;text-align:center}#meta{flex:1;min-width:150px}
canvas{width:100%;display:block;border:1px solid #d6dfe5;margin:10px 0}
a{color:#087469}p{margin:10px 0}small,footer{color:#516678}footer{margin:14px 0}
#risk{color:#974122}#source{margin-right:auto}
@media(max-width:850px){section{display:flex;flex-direction:column-reverse}aside{position:static;width:100%}}
</style>
<header><strong id="heading"></strong><span id="progress"></span>
<input type="file" id="file" accept=".json,application/json" hidden>
<button id="resume">导入 JSON 续审</button><button id="download">导出复核 JSON</button></header>
<main><nav>
<select id="status" aria-label="复核状态"><option value="">全部状态</option><option value="pending">待复核</option><option value="accept">已确认</option><option value="reject">已拒绝</option></select>
<select id="category" aria-label="类别"><option value="">全部类别</option></select>
<select id="ink" aria-label="墨色"><option value="">全部墨色</option><option value="color">以彩色为主</option><option value="gray">灰黑及混色</option></select>
<select id="flag" aria-label="风险"><option value="">全部风险</option><option value="*">有风险标记</option></select>
<select id="order" aria-label="排序"><option value="">原页顺序</option><option value="simple">先看风险较少的字</option><option value="confidence">行分数从高到低</option></select>
<input id="query" placeholder="搜索原字或改字" aria-label="搜索原字或改字">
<button id="undo" disabled>撤销上次</button><span id="count"></span><span role="status" id="message"></span></nav>
<section><article><div id="grid"></div><div class="row"><button id="prev">上一组</button><span id="range"></span><button id="next">下一组</button></div></article>
<aside id="detail" hidden>
<div class="row"><img id="preview" alt="候选切片"><div id="meta"><strong id="label"></strong><p id="risk"></p><small id="coords"></small></div></div>
<canvas width="1200" height="480" aria-label="清理页上下文，橙框为裁切范围"></canvas>
<div class="row"><a id="source" target="_blank" rel="noopener"></a><label>放大 <input type="range" id="zoom" min="1" max="8" value="3"></label></div>
<p>只确认笔画完整、归属清楚的手写单字。识别有误可改字，印刷残留或切错请拒绝。</p>
<div class="row"><label>字 <input id="letter" autocomplete="off"></label>
<button id="accept" class="yes">确认并继续</button><button id="reject" class="no">拒绝</button><button id="skip">跳过</button></div>
</aside></section>
<footer>操作只保留在本页，刷新或关闭前请导出。JSON 仅包含已确认和已拒绝的记录，需另行导入。行识别分数仅供参考。<br><span id="job"></span></footer>
</main>
<script type="application/json" id="payload">__DATA__</script>
<script>
'use strict';
const el=id=>document.getElementById(id), data=JSON.parse(el('payload').textContent), rows=data.records;
const decisions=new Map(), historyStack=[], size=24, names={pending:'待复核',accept:'已确认',reject:'已拒绝'};
const labels={han:'汉字',latin:'拉丁字母',digit:'数字',math:'数学符号',punctuation:'标点',other:'其他',
 review_only:'整页需人工复核',possible_print:'可能残留印刷字',low_confidence:'行分数低',estimated_split:'估算分界',
 possible_formula:'疑似公式',vertical_order:'竖排顺序待核',tilted:'文字倾斜',touching:'可能连笔',tiny:'切片过小',edge:'笔画贴边'};
const label=k=>Object.hasOwn(labels,k)?labels[k]:k;
const validChar=s=>typeof s==='string'&&[...s].length===1&&!/[\s\p{C}]/u.test(s);
const state=r=>decisions.get(r.glyph_id)?.action || 'pending', letter=r=>decisions.get(r.glyph_id)?.character ?? r.character;
let visible=[], index=0, dirty=false;
el('heading').textContent=data.writer_id+' · 候选字形复核';
el('job').textContent='任务 '+data.job;
for(const category of new Set(rows.map(r=>r.category))) el('category').add(new Option(label(category),category));
for(const flag of new Set(rows.flatMap(r=>r.flags))) el('flag').add(new Option(label(flag),flag));
function filter(start=0){
 const status=el('status').value, category=el('category').value, flag=el('flag').value, q=el('query').value.trim();
 visible=rows.filter(r=>(!status||state(r)===status)&&(!category||category===r.category)&&
    (!el('ink').value||el('ink').value===r.ink)&&
    (!flag||(flag==='*'?r.flags.length:r.flags.includes(flag)))&&(!q||q.includes(r.character)||q.includes(letter(r))));
 if(el('order').value==='simple')visible.sort((a,b)=>a.flags.length-b.flags.length||b.confidence-a.confidence);
 if(el('order').value==='confidence')visible.sort((a,b)=>b.confidence-a.confidence);
 draw(Math.min(start,Math.max(visible.length-1,0)));
}
function draw(i){
 index=i;
 const start=Math.floor(index/size)*size, end=Math.min(start+size,visible.length), grid=el('grid');
 el('progress').textContent='已处理 '+decisions.size+' / '+rows.length+(dirty?' · 未导出':'');
 el('count').textContent='匹配 '+visible.length+' 项';
 el('range').textContent=end?(start+1)+' – '+end:'没有匹配的候选';
 el('prev').disabled=!start; el('next').disabled=end===visible.length;
 el('undo').disabled=!historyStack.length; el('download').disabled=!decisions.size;
 grid.replaceChildren();
 visible.slice(start,end).forEach((r,j)=>{
   const b=document.createElement('button'), img=new Image(), tag=document.createElement('small');
   img.src=r.image; img.alt='切片'; tag.textContent=names[state(r)]+(r.flags.length?' · ⚠':'');
   b.append(img,letter(r),tag); b.setAttribute('aria-current',start+j===index);
   b.onclick=()=>draw(start+j); grid.append(b);
 });
 const r=visible[index]; el('detail').hidden=!r;
 if(!r)return;
 const e=r.evidence;
 el('preview').src=r.image; el('letter').value=letter(r); el('letter').setCustomValidity('');
 el('label').textContent='原字「'+r.character+'」 · '+label(r.category)+' · '+names[state(r)];
 el('risk').textContent=r.flags.map(label).join('、')||'无风险标记';
 el('coords').textContent='行分数 '+(100*r.confidence).toFixed(1)+'% · 第 '+(e.line_index+1)+' 行 · 裁切框 '+e.box.join(', ');
 el('source').textContent=e.source+' · 第 '+e.page+' 页 ↗';
 el('source').href=data.pages[e.key];
 const canvas=document.querySelector('canvas'), ctx=canvas.getContext('2d'), pic=new Image();
 const [l,t,right,bottom]=e.box, w=right-l, h=bottom-t;
 ctx.clearRect(0,0,canvas.width,canvas.height);
 function paint(){
   if(visible[index]!==r||!pic.naturalWidth)return;
   const scale=Math.min(1200/w,480/h)*el('zoom').value/10;
   ctx.clearRect(0,0,1200,480);
   ctx.drawImage(pic,600-(l+w/2)*scale,240-(t+h/2)*scale,pic.width*scale,pic.height*scale);
   ctx.strokeStyle='#d25816';ctx.lineWidth=3;
   ctx.strokeRect(598-w*scale/2,238-h*scale/2,w*scale+4,h*scale+4);
 }
 pic.onload=paint; el('zoom').oninput=paint; pic.src=el('source').href;
}
function decide(action){
 const r=visible[index], id=r.glyph_id, field=el('letter'), character=action==='accept'?field.value:r.character;
 if(!validChar(character)){
   field.setCustomValidity('请输入一个可见字符');field.reportValidity();return;
 }
 historyStack.push({id,old:decisions.get(id)});
 decisions.set(id,{glyph_id:id,action,character}); dirty=true;
 if(el('status').value||el('query').value){
   filter(index);
   if(visible[index]===r&&index+1<visible.length)draw(index+1);
 }else draw(Math.min(index+1,visible.length-1));
}
for(const id of ['category','flag','status','query','order','ink'])el(id).oninput=()=>filter();
el('prev').onclick=()=>draw((Math.floor(index/size)-1)*size);
el('next').onclick=()=>draw((Math.floor(index/size)+1)*size);
el('letter').oninput=()=>el('letter').setCustomValidity('');
el('accept').onclick=()=>decide('accept');el('reject').onclick=()=>decide('reject');
el('skip').onclick=()=>draw((index+1)%visible.length);
el('undo').onclick=()=>{
 const {id,old}=historyStack.pop();if(old)decisions.set(id,old);else decisions.delete(id);
 dirty=decisions.size>0;
 for(const key of ['category','flag','status','query','order','ink'])el(key).value='';
 filter(rows.findIndex(r=>r.glyph_id===id));
};
const fields=(obj,keys)=>obj&&typeof obj==='object'&&Object.keys(obj).length===keys.length&&keys.every(k=>Object.hasOwn(obj,k));
el('resume').onclick=()=>{
 if(dirty){el('message').textContent='请先导出本页修改，再导入续审文件。';return}
 el('file').click();
};
el('file').onchange=async()=>{
 const file=el('file').files[0];el('file').value='';
 if(!file)return;
 try{
   if(file.size>32*1024*1024)throw Error('文件过大');
   const doc=JSON.parse(await file.text());
   if(!fields(doc,['writer_id','job','decisions'])||doc.writer_id!==data.writer_id||doc.job!==data.job||
      !Array.isArray(doc.decisions)||!doc.decisions.length||doc.decisions.length>rows.length)throw Error('人物、任务或格式不匹配');
   const byId=new Map(rows.map(r=>[r.glyph_id,r])), incoming=new Map();
   for(const d of doc.decisions){
     if(!fields(d,['glyph_id','action','character'])||!byId.has(d.glyph_id)||incoming.has(d.glyph_id)||
        !['accept','reject'].includes(d.action)||!validChar(d.character)||
        (d.action==='reject'&&d.character!==byId.get(d.glyph_id).character))throw Error('无效或重复的复核记录');
     incoming.set(d.glyph_id,d);
   }
   if(dirty)throw Error('请先导出本页修改');
   if(decisions.size&&!confirm('用此文件替换本页已导出的复核记录？'))return;
   decisions.clear();historyStack.length=0;
   incoming.forEach((d,id)=>decisions.set(id,d));
   for(const k of ['category','flag','query','ink'])el(k).value='';
   el('status').value=decisions.size===rows.length?'':'pending';
   filter();el('message').textContent='已导入 '+decisions.size+' 项';
 }catch(e){el('message').textContent='导入失败 · '+(e instanceof SyntaxError?'JSON 格式错误':e.message)}
};
el('download').onclick=()=>{
 const doc={writer_id:data.writer_id,job:data.job,decisions:[...decisions.values()]};
 const a=document.createElement('a');
 a.href=URL.createObjectURL(new Blob([JSON.stringify(doc,null,2)],{type:'application/json'}));
 a.download='decisions-'+data.writer_id+'-'+data.job+'.json';a.click();
 setTimeout(()=>URL.revokeObjectURL(a.href),5000);dirty=false;el('message').textContent='已发起下载，请核对文件。';draw(index);
};
window.addEventListener('beforeunload',e=>{if(dirty){e.preventDefault();e.returnValue=true}});
if(location.hash==='#color-han'){
 el('category').value='han';el('ink').value='color';el('order').value='simple';
}
filter();
</script></html>"""
