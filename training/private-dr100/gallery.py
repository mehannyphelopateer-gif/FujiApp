import json, sys
from pathlib import Path
from PIL import Image
import numpy as np
data=json.load(open('native.json'))
assert len(data)==15
for folder,key in [('browser','new'),('corrected','plain')]:
 doc=json.load(open(folder+'.json'))
 assert not doc['external'] and len(doc['results'])==15
 for i,case in enumerate(doc['results']):
  row=data[i]
  assert case['i']==i and row['i']==i
  expected=row[key if i<12 else 'old']['l1']
  assert abs(case['current']-expected)<1e-6 and abs(case['old']-row['old']['l1'])<1e-6
  if i<12:assert case['current']<case['identity']
  else:assert case['unchanged'] and Path(f'{folder}/{i}-0.png').read_bytes()==Path(f'{folder}/{i}-1.png').read_bytes()
  for j in range(3):
   im=Image.open(f'{folder}/{i}-{j}.png')
   assert im.size==(case['width'],case['height'])
 if folder=='corrected':print('Browser replay error',max(abs(c['current']-row['plain' if c['i']<12 else 'old']['l1']) for row,c in zip(data,doc['results'])))
adaptive = '--adaptive' in sys.argv
if adaptive:
 rows = json.load(open('adaptive-native.json'))
 rendered = json.load(open('adaptive.json'))
 assert not rendered['external'] and len(rows)==len(rendered['results'])==15
 for i,(row,item) in enumerate(zip(rows,rendered['results'])):
  assert i==row['i']==item['i']
  assert abs(row['after']['luma']-item['afterY'])<1e-6
  for j in range(3):
   with Image.open(f'adaptive/{i}-{j}.png') as im:
    assert im.size==(item['width'],item['height'])
  data[i]['adaptive']=row['after']
html="""<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src 'none';img-src file: 'self';style-src 'unsafe-inline';script-src 'unsafe-inline'"><title>FujiApp · DR100 brightness</title>
<style>
*{box-sizing:border-box}body{background:#101112;color:#eee;font:15px system-ui;margin:0 auto;max-width:1900px;padding:2vw}header,nav,section{display:flex;gap:7px;align-items:center;flex-wrap:wrap}header,section{justify-content:space-between}h1{font-size:24px;letter-spacing:-.6px;margin:4px 0}b,small,.accent{color:#e7bb74}p{color:#bbb;line-height:1.55;margin:10px 0 16px}button,select{font:inherit;border:1px solid #444;border-radius:8px;background:#202124;color:#ddd;cursor:pointer;padding:8px 12px}button[aria-pressed=true]{background:#e7bb74;color:#181818;border-color:#e7bb74}section{margin:16px 0 12px}main{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}figure{margin:0;text-align:center}figcaption{margin-bottom:8px;font-weight:600}img{display:block;width:100%;height:60vh;object-fit:contain;background:#090909;border-radius:8px;cursor:zoom-in}main.large{grid-template-columns:1fr}main.large img{height:76vh;cursor:zoom-out}footer{color:#aaa;font-size:13px;padding:15px 0} @media(max-width:760px){main{grid-template-columns:1fr}img{height:50vh}}
</style>
<header><h1>FujiApp <b>/</b> DR100 brightness</h1><small>PRIVATE TEST · X100VI</small></header>
<p>Photos 9 and 11 had the two original brightness failures. Select any frame or use the arrow keys. Click an image to enlarge it.</p>
<nav></nav><section><strong id="frame"></strong><select aria-label="Correction" id="mode"><option value="plain">Tone curve with RAW colors</option><option value="new">Tone curve with model colors</option></select></section>
<main></main>
<footer>Brightness is mean absolute linear luminance error. Color is mean ΔE₀₀. Lower is better. The scores use unrounded model outputs from the offline check. The pictures are saved from the private app. DR200 and DR400 are unchanged controls.</footer>
<script>
const rows=DATA,nav=document.querySelector('nav'),main=document.querySelector('main'),mode=document.querySelector('select')
let idx=8,zoom=-1
function show(i){
 idx=(i+rows.length)%rows.length
 const r=rows[idx],control=idx>=12,key=control?'old':mode.value,folder=mode.value==='plain'?'corrected':'browser'
 mode.disabled=control
 document.querySelector('#frame').textContent='Photo '+(idx+1)+' · DR'+r.dr+(control?' · control':idx===8||idx===10?' · original failure':'')
 Array.from(nav.children).forEach((b,j)=>b.setAttribute('aria-pressed',String(j===idx)))
 main.classList.toggle('large',zoom>=0);main.replaceChildren()
 ;['Before',control?'Unchanged':'Corrected','Fuji reference'].forEach((title,j)=>{
 if(zoom>=0&&j!==zoom)return
 const f=document.createElement('figure'),c=document.createElement('figcaption'),a=new Image(),m=j===0?r.old:r[key]
 c.textContent=title+(j===2?'':' · Brightness '+m.luma.toFixed(4)+' · Color '+m.color.toFixed(2))
 if(j===1)c.className='accent'
 a.alt=title;a.src=folder+'/'+idx+'-'+j+'.png';a.onclick=()=>{zoom=zoom===j?-1:j;show(idx)}
 f.append(c,a);main.append(f)})}
rows.forEach((r,i)=>{const b=document.createElement('button');b.textContent=i<12?String(i+1):['DR200','DR400 K','DR400 Auto'][i-12];b.onclick=()=>show(i);nav.append(b)})
document.onkeydown=e=>{if(e.target===mode)return;if(e.key==='ArrowLeft')show(idx-1);if(e.key==='ArrowRight')show(idx+1);if(e.key==='Escape'){zoom=-1;show(idx)}};mode.onchange=()=>show(idx);show(8)
</script></html>"""
if adaptive:
 html=html.replace('Photos 9 and 11 had the two original brightness failures.', 'Compare the previous curve with the new brightness adjustment. Photos 9 and 11 keep their previous correction.').replace('aria-label="Correction"', 'aria-label="Correction"').replace('<option value="plain">','<option value="adaptive" selected>Adaptive brightness vs previous curve</option><option value="plain">')
 html=html.replace('let idx=8','let idx=0').replace('show(8)','show(0)').replace("folder=mode.value==='plain'?", "folder=mode.value==='adaptive'?'adaptive':mode.value==='plain'?")
 html=html.replace("m=j===0?r.old:r[key]", "m=j===0?(mode.value==='adaptive'&&!control?r.plain:r.old):r[key]").replace("['Before',control?'Unchanged':'Corrected'", "[mode.value==='adaptive'&&!control?'Previous curve':'Neural average',control?'Unchanged':mode.value==='adaptive'?'Adaptive':'Corrected'")
 html=html.replace('m.luma.toFixed(4)','m.luma.toFixed(6)').replace(' · original failure',' · preserved result')
Path('Adaptive.html' if adaptive else 'FujiApp.html').write_text(html.replace('DATA',json.dumps(data)))
