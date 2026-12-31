"""Package private app renders for viewing without a server or browser storage."""
import json
import sys
from pathlib import Path

automatic = '--auto-exposure' in sys.argv
folder = 'automatic' if automatic else 'edits'
run = json.loads(Path(folder+'.json').read_text())
rows = run['results']
assert not run['external'] and [x['i'] for x in rows] == list(range(15))
for i, row in enumerate(rows):
    if not automatic:
        assert row['stops'] == (.30 if i == 0 else 0)
    if row['stops']:
        assert row['dr'] == 100 and row['afterY'] < row['beforeY']
    assert row['afterY'] <= row['beforeY']
    if i == 0:
        assert row['afterY'] <= row['neuralY']
    if not row['stops']:
        assert Path(f'{folder}/{i}-1.png').read_bytes() == Path(f'adaptive/{i}-1.png').read_bytes()
    assert Path(f'{folder}/{i}-0.png').read_bytes() == Path(f'adaptive/{i}-1.png').read_bytes()
    assert Path(f'{folder}/{i}-2.png').read_bytes() == Path(f'adaptive/{i}-2.png').read_bytes()

# Share the established private-gallery styles. No network or application dependencies.
header = Path('Adaptive.html').read_text().split('<header>')[0]
intro = ('Automatic exposure uses image brightness and the neural estimate. No saved edits are applied.'
         if automatic else 'Photo 1 has a manual +0.30-stop edit. All other previews retain the adaptive settings.')
page = """<header><h1>FujiApp <b>/</b> Exposure review</h1><small>PRIVATE · X100VI</small></header>
<p>INTRO Click an image to enlarge it.</p>
<nav></nav><section><strong id="frame"></strong><select aria-label="Compare against">
<option value="neural">Original neural model</option><option value="auto">Previous adaptive preview</option>
</select></section><main></main>
<footer>Brightness error is measured against the Fuji reference in linear light. Lower is better. The private app used saved development frames. Results on new photos are unverified.</footer>
<script>
const rows=DATA,nav=document.querySelector('nav'),main=document.querySelector('main'),mode=document.querySelector('select')
let idx=0,zoom=-1
function show(i){
 idx=(i+rows.length)%rows.length
 const r=rows[idx], neural=mode.value==='neural'
 document.querySelector('#frame').textContent='Photo '+(idx+1)+' · DR'+r.dr+(r.stops?' · +'+r.stops.toFixed(3)+' stops':' · unchanged')
 Array.from(nav.children).forEach((b,j)=>b.setAttribute('aria-pressed',String(j===idx)))
 main.classList.toggle('large',zoom>=0);main.replaceChildren()
 const titles=[neural?'Original neural':'Adaptive',r.stops?'LABEL':'Adaptive unchanged','Fuji reference']
 titles.forEach((title,j)=>{
 if(zoom>=0&&j!==zoom)return
 const f=document.createElement('figure'),c=document.createElement('figcaption'),a=new Image()
 const score=j===0?(neural?r.neuralY:r.beforeY):r.afterY
 c.textContent=title+(j===2?'':' · Error '+score.toFixed(6))
 if(j===1)c.className='accent'
 a.alt=title;a.src=(neural&&j===0?'corrected':'FOLDER')+'/'+idx+'-'+j+'.png'
 a.onclick=()=>{zoom=zoom===j?-1:j;show(idx)}
 f.append(c,a);main.append(f)})}
rows.forEach((r,i)=>{const b=document.createElement('button');b.textContent=i<12?String(i+1):['DR200','DR400 K','DR400 Auto'][i-12];b.onclick=()=>show(i);nav.append(b)})
document.onkeydown=e=>{if(e.target===mode)return;if(e.key==='ArrowLeft')show(idx-1);if(e.key==='ArrowRight')show(idx+1);if(e.key==='Escape'){zoom=-1;show(idx)}}
mode.onchange=()=>show(idx);show(0)
</script></html>"""
page = page.replace('INTRO',intro).replace('LABEL','Automatic' if automatic else 'Edited').replace('FOLDER',folder)
Path('Automatic.html' if automatic else 'Exposure.html').write_text(header+page.replace('DATA',json.dumps(rows,allow_nan=False)))
