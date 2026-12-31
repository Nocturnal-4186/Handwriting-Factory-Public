"""Self-contained viewer for generated variable-width strokes."""
import json


def export(dest,report):
    data = {key:report[key] for key in ('known','unseen')}
    html = """<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>笔迹对照 · 4.8</title>
<style>
body{background:#f5f3ed;color:#233c38;max-width:960px;margin:4vh auto;padding:0 4vw;font:16px/1.7 Microsoft YaHei,sans-serif}
button,select{font:inherit;color:inherit;border:1px solid #bdc7bb;padding:5px 11px;background:white;border-radius:7px;margin:3px;cursor:pointer}
.active{background:#20584b;color:white}main{display:grid;grid-template-columns:repeat(3,1fr);gap:1vw;margin:20px 0}
article{background:white;border-radius:12px;text-align:center;padding:14px 0}canvas{display:block;width:100%}
input{accent-color:#20584b;vertical-align:middle;width:min(43vw,320px)}small,p{color:#516861}
</style><small>HANDWRITING FACTORY　/　4.8　/　本机实验</small>
<h1>字形、连笔与粗细</h1>
<select id="group"><option value="known">已学字 · 可用同字引导</option><option value="unseen">未见字 · 复测</option></select>
<div id="buttons"></div><main><article>原笔迹<canvas></canvas></article><article>上一版<canvas></canvas></article><article>新版预览<canvas></canvas></article></main>
粗细变化 <input type="range" id="weight" min="0" max="170" value="100"><output id="percent"></output> <button id="reset">恢复</button>
<p id="info"></p><small>滑块只调整预览。0% 为等宽，100% 为本轮输出。原笔迹来自 PDF，轨迹与粗细均为估计。识别器参与筛选，所有生成字均待复核。</small>
<script>
const data=DATA_HERE, $=id=>document.getElementById(id), canvases=[...document.querySelectorAll('canvas')];
for(const c of canvases)c.width=c.height=512;
let row;
function bitmap(i,a){
 const ctx=canvases[i].getContext('2d'), tile=document.createElement('canvas');
 tile.width=tile.height=64; const t=tile.getContext('2d'), im=t.createImageData(64,64);
 a.flat().forEach((v,j)=>im.data.set([v,v,v,255],4*j));t.putImageData(im,0,0);ctx.drawImage(tile,0,0,512,512)
}
function paint(){
 const ctx=canvases[2].getContext('2d'), k=Number($('weight').value)/100;
 $('percent').textContent=Math.round(k*100)+'%';
 ctx.setTransform(8,0,0,8,0,0);ctx.clearRect(0,0,64,64);ctx.lineCap='round';
 for(const s of row.strokes)for(let i=1;i<s.length;i++){
  const [x,y,w]=s[i-1],[a,b,z]=s[i];ctx.lineWidth=Math.max(.35,2.4+k*((w+z)/2-2.4));
  ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(a,b);ctx.stroke()
 }
}
function load(){
 const g=data[$('group').value], box=$('buttons');box.replaceChildren();
 for(const [c,r] of Object.entries(g)){
 const b=document.createElement('button');b.textContent=c;box.append(b);
 b.onclick=()=>{row=r;for(const btn of box.children)btn.classList.toggle('active',btn===b);
 bitmap(0,r.reference);bitmap(1,r.previous);paint();
 $('info').textContent=(r.guided?'使用同字轨迹引导':'未使用同字轨迹引导')+'　·　新增牵丝 '+r.links+' 处　·　'+(r.ocr[1]?'识别相符':'识别未通过')}
 }
 box.firstChild.click()
}
$('group').onchange=load;$('weight').oninput=paint;$('reset').onclick=()=>{$('weight').value=100;paint()};load()
</script></html>"""
    (dest/'index.html').write_text(html.replace('DATA_HERE',json.dumps(data)),encoding='utf8')
