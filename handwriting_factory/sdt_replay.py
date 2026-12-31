"""Local replay of SDT output only, with the source raster kept static."""
import json
from pathlib import Path
import re
from .factory import read, checked
from .study45 import source


def replay(writer,trial):
    root,doc = source(writer)
    doc.close()
    if not re.fullmatch("[0-9a-f]{32}",trial):
        raise ValueError("invalid trial")
    base = checked(root.parent/"eval46")
    dest = checked(base/trial)
    results = json.loads(read(dest/"results.json",10000000))
    bundle = json.loads(read(base/"samples.json",12000000))
    if results["writer"]!=writer or bundle["writer"]!=writer:
        raise ValueError("writer mismatch")
    guided = json.loads(read(dest/"guided.json",10000000)) if (dest/"guided.json").exists() else {}
    chars = {}
    for c,result in results["personal_outputs"].items():
        if not re.fullmatch("[一-鿿]",c):
            raise ValueError("invalid character")
        refs = sorted([s for s in bundle["rows"] if s["char"]==c],key=lambda s:s["line"])
        chars[c] = dict(guided=guided[c]["paths"] if c in guided else None,personal=result["paths"],original=results["base_outputs"][c]["paths"],
                        refs=[dict(page=s["page"],sample=s["sample"]) for s in refs])
    html = """<!doctype html><html lang=zh><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>SDT · 连笔对照</title><style>
body{margin:5vh auto;padding:0 4vw;max-width:1050px;background:#f4f5ef;color:#153735;font:16px/1.75 Microsoft YaHei,sans-serif}
small,a{color:#26675d}h1{margin:8px 0}button{border:1px solid #bfcfc6;border-radius:7px;background:white;color:inherit;font:inherit;padding:5px 12px;cursor:pointer;margin:3px}
button.active,button:hover{background:#195d52;color:white}main{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:24px 0}
article{text-align:center;background:white;padding:14px;border-radius:13px}canvas{width:100%;display:block;aspect-ratio:1}
input{width:min(400px,65vw);accent-color:#195d52}aside{color:#4e625d}#names{margin:15px 0}
@media(max-width:600px){article{padding:4px;font-size:13px}main{gap:5px}}</style>
<a href="index.html">← 返回实验对照</a><h1>查看连笔与提笔位置</h1>
<aside>样本用途及评估范围见实验对照。</aside>
<div id="names"></div><main>
<article><span id="first">预训练 + 个人参考</span><canvas width=480 height=480></canvas><small></small></article>
<article><span id="second">个人微调</span><canvas width=480 height=480></canvas><small></small></article>
<article>本人实采<canvas width=480 height=480></canvas><small></small></article>
</main>
<button id="mode">改看自由生成与同字引导</button><button id="play">回放</button><input id="pos" type=range min=0 max=100 value=100>
<button id="change">切换实采</button>
<p>生成轨迹按模型输出顺序绘制，每次提笔后换色。两栏按各自轨迹进度同步。实采图保持静止，真实速度和笔顺未知。</p>
<script>
const bank=DATA_HERE, canv=[...document.querySelectorAll("canvas")], labels=[...document.querySelectorAll("small")];
let guided=true; let key=Object.keys(bank).sort()[0],ref=0,frame;
const pos=document.querySelector("#pos"),change=document.querySelector("#change");
function trace(ctx,paths,frac){
 let dots=paths.flat(),xx=dots.map(p=>p[0]),yy=dots.map(p=>p[1]);
 let l=Math.min(...xx),t=Math.min(...yy),w=Math.max(...xx)-l,h=Math.max(...yy)-t,s=396/Math.max(w,h,0.001);
 let rem=Math.floor(dots.length*frac);
 ctx.lineWidth=16;ctx.lineJoin="round";ctx.lineCap="round";
 paths.forEach((path,i)=>{
  ctx.strokeStyle=["#153c38","#b05224","#176d9c","#993d6a","#678335","#7c5c9c"][i%6];
  ctx.beginPath();
  path.forEach(([x,y],j)=>{if(rem-->0){let a=240+s*(x-l-w/2),b=240+s*(y-t-h/2);if(!j){ctx.moveTo(a,b);ctx.lineTo(a+.1,b)}else ctx.lineTo(a,b)}});
  ctx.stroke();
 });
}
function draw(){
 const obj=bank[key],use=guided&&obj.guided;
 const mode=document.querySelector("#mode");
 mode.disabled=!obj.guided;mode.textContent=!obj.guided?"无同字引导":use?"改看原始模型与自由生成":"改看自由生成与同字引导";
 document.querySelector("#first").textContent=use?"自由生成":"预训练 + 个人参考";
 document.querySelector("#second").textContent=use?"同字引导":"自由生成";
 canv.forEach((el,i)=>{
 const ctx=el.getContext("2d");ctx.clearRect(0,0,480,480);
 if(i<2){let lines=use?(i?obj.guided:obj.personal):(i?obj.personal:obj.original);trace(ctx,lines,pos.value/100);labels[i].textContent=lines.length+" 段生成笔迹";return}
 let r=obj.refs[ref];change.disabled=obj.refs.length<2;
 if(!r){labels[i].textContent="无实采";return}
 labels[i].textContent="第 "+r.page+" 页 · "+(ref+1)+" / "+obj.refs.length;
 const img=document.createElement("canvas");img.width=img.height=64;
 const c=img.getContext("2d"),p=c.createImageData(64,64);
 r.sample.flat().forEach((v,j)=>p.data.set([v,v,v,255],4*j));c.putImageData(p,0,0);ctx.drawImage(img,0,0,480,480);
 });
 document.querySelectorAll("#names button").forEach(b=>b.classList.toggle("active",b.textContent===key));
}
for(const c in bank){let b=document.createElement("button");b.textContent=c;b.onclick=()=>{cancelAnimationFrame(frame);key=c;ref=0;pos.value=100;draw()};document.querySelector("#names").append(b)}
document.querySelector("#mode").onclick=()=>{guided=!guided;draw()};change.onclick=()=>{ref=(ref+1)%bank[key].refs.length;draw()};
pos.oninput=()=>{cancelAnimationFrame(frame);draw()};
document.querySelector("#play").onclick=()=>{cancelAnimationFrame(frame);let start=performance.now();function tick(now){pos.value=Math.min(100,(now-start)/28);draw();if(+pos.value<100)frame=requestAnimationFrame(tick)}frame=requestAnimationFrame(tick)};
draw()</script></html>"""
    (dest/"replay.html").write_text(html.replace("DATA_HERE",json.dumps(chars,ensure_ascii=False)),encoding="utf8")


if __name__=="__main__":
    import sys
    replay(*sys.argv[1:])


