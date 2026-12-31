"""Local holdout scorecard. No access to the captured glyph library."""
import json
from html import escape

from .glyph_job import sha


def write_evaluation(stage):
    raw = (stage / "manifest.json").read_bytes()
    doc = json.loads(raw)
    data = {k: doc[k] for k in ("writer_id", "trial", "job", "review", "model")}
    data.update(schema="holdout-v1", manifest_sha256=sha(raw), items=[])
    records = {r["character"]: r for r in doc["records"] if r["purpose"] == "validation"}
    for check in doc["validation"]:
        c = check["character"]
        row = records[c]
        data["items"].append(dict(character=c, base=f"{ord(c):04X}-base.png",
                                  generated=row["image"], flags=row["flags"],
                                  samples=[r["image"] for r in check["captures"]],
                                  before=check["before"], after=check["after"]))
    page = PAGE.replace("__WRITER__", escape(doc["writer_id"])).replace(
        "__DATA__", json.dumps(data).replace("<", r"\u003c"))
    (stage / "evaluation.html").write_text(page, encoding="utf8")


PAGE = r"""<!doctype html>
<html lang="zh-CN"><meta charset=utf-8><meta name="viewport" content="width=device-width">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self' file:; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>留出字评估</title>
<style>
body{margin:auto;max-width:980px;padding:1rem;font:16px/1.6 system-ui;color:#183549;background:#f3f6f7}
section,header{padding:1em;background:white;border-radius:12px;margin:1em 0}
header{position:sticky;top:0;box-shadow:0 4px 14px #1231}
button,select{font:inherit;border:1px solid #abc;border-radius:6px;padding:.3em;margin:.2em}
button{background:#075f60;color:white;cursor:pointer;padding:.4em 1em}
img{width:128px;vertical-align:middle} h2{margin:0} label{display:inline-block}
strong{color:#075f60} small{color:#805018} input{max-width:100%}
</style>
<h1>留出字评估 · __WRITER__</h1>
<p>对照同字的实采样本，分别判断模板和生成字。错字看能否认作目标字，缺笔看有无漏掉必要笔画，两项可同时选有。
风格按倾斜、粗细和结构综合打分，1 很不像，3 一般，5 很像。看不清选存疑。</p>
<p>重复只统计生成图与实采或此前生成图完全相同的情况，同字重合也会提示。Dice 衡量像素重合。两项都不代替人工判断。</p>
<header><strong id="total"></strong> <button id="download">导出 JSON</button>
<label>载入进度 <input type=file id="resume" accept=".json"></label>
<div id="stats"></div><small id="message">关闭前请导出。仅汇总两栏均填完的字，存疑单列。</small></header>
<main></main>
<script>
const source=__DATA__;
const sides=['base','generated'], fields=['wrong','missingStroke','style'];
const options=[['无','有','存疑'],['无','有','存疑'],['1','2','3','4','5','存疑']];
const el=id=>document.getElementById(id);
function add(parent,tag,text=''){
  const n=document.createElement(tag); n.textContent=text; parent.append(n); return n;
}
const cards=source.items.map(item=>{
  const box=add(document.querySelector('main'),'section');
  add(box,'h2',item.character+' · 实采 × '+item.samples.length);
  for(const name of item.samples) add(box,'img').src=name;
  const inputs=[];
  for(const side of sides){
    const line=add(box,'div');
    add(line,'strong',side==='base'?'模板':'生成');
    add(line,'img').src=item[side];
    fields.forEach((key,i)=>{
      const label=add(line,'label',['错字','缺笔','风格'][i]);
      const sel=add(label,'select');
      sel.add(new Option('待评',''));
      for(const v of options[i]) sel.add(new Option(v,v));
      sel.onchange=update;
      inputs.push({side,key,sel});
    });
  }
  const flags=item.flags.map(x=>x==='duplicate'?'完全重复':'相对模板变化大');
  add(box,'small','Dice '+item.before.toFixed(3)+' → '+item.after.toFixed(3)+'  '+flags.join(' · '));
  return {item,inputs};
});
function update(){
  const ratings=cards.map(({item,inputs})=>{
    const r={character:item.character,base:{},generated:{}};
    for(const {side,key,sel} of inputs) r[side][key]=sel.value;
    return r;
  });
  const done=ratings.filter(r=>sides.every(s=>Object.values(r[s]).every(Boolean)));
  const mean=a=>a.length?a.reduce((x,y)=>x+y,0)/a.length:null;
  const fmt=x=>x===null?'—':x.toFixed(3);
  const all=source.items;
  const summary={complete:done.length,total:all.length,
    duplicate:all.filter(x=>x.flags.includes('duplicate')).length,
    before:mean(all.map(x=>x.before)),after:mean(all.map(x=>x.after))};
  summary.diceDelta=summary.after-summary.before;
  el('total').textContent='已评 '+done.length+' / '+all.length;
  el('stats').textContent='全部留出字 · 重复 '+summary.duplicate+' 字 · Dice '+fmt(summary.before)+' → '+fmt(summary.after)+'（差值 '+fmt(summary.diceDelta)+'）';
  const paired=done.filter(r=>sides.every(s=>r[s].style!=='存疑'));
  for(const s of sides){
    const count=(key,v)=>done.filter(r=>r[s][key]===v).length;
    const a=summary[s]={wrong:count('wrong','有'),wrongUnsure:count('wrong','存疑'),
      missingStroke:count('missingStroke','有'),strokeUnsure:count('missingStroke','存疑'),
      style:mean(paired.map(r=>Number(r[s].style))),styleUnsure:count('style','存疑')};
    add(el('stats'),'div',(s==='base'?'模板':'生成')+' · 错字 '+a.wrong+'（存疑 '+a.wrongUnsure+'）缺笔 '+a.missingStroke+'（存疑 '+a.strokeUnsure+'）风格 '+fmt(a.style)+'（存疑 '+a.styleUnsure+'）');
  }
  summary.stylePairs=paired.length;
  summary.styleDelta=paired.length?summary.generated.style-summary.base.style:null;
  add(el('stats'),'strong','风格均分差（生成 − 模板） '+fmt(summary.styleDelta)+' · 可比 '+paired.length+' 字');
  return {...source,ratings,summary};
}
el('download').onclick=()=>{
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([JSON.stringify(update(),null,2)],{type:'application/json'}));
  a.download='holdout-'+source.trial+'.json'; a.click(); setTimeout(()=>URL.revokeObjectURL(a.href),5000);
};
el('resume').onchange=async e=>{
  const file=e.target.files[0]; if(!file)return;
  try{
    if(file.size>16000000)throw Error();
    const doc=JSON.parse(await file.text());
    for(const key of ['schema','writer_id','trial','job','review','manifest_sha256'])
      if(doc[key]!==source[key])throw Error();
    if(!Array.isArray(doc.ratings)||doc.ratings.length!==cards.length)throw Error();
    const changes=[];
    cards.forEach(({item,inputs},i)=>{
      const r=doc.ratings[i];
      if(r.character!==item.character)throw Error();
      for(const {side,key,sel} of inputs){
        const value=r[side][key];
        if(!Array.from(sel.options).some(o=>o.value===value))throw Error();
        changes.push([sel,value]);
      }
    });
    for(const [sel,value] of changes)sel.value=value;
    update(); el('message').textContent='进度已载入，汇总已重新计算。';
  }catch{el('message').textContent='文件与本次实验不符或评分无效，原进度未改。'}
  e.target.value='';
};
update();
</script></html>"""
