"""Package private app renders for viewing without a server or browser storage."""
import json
import sys
from pathlib import Path

color = '--color' in sys.argv
shadows = color or '--shadows' in sys.argv
baseline = 'shadows' if color else 'automatic' if shadows else 'adaptive'
automatic = shadows or '--auto-exposure' in sys.argv
folder = 'color' if color else 'shadows' if shadows else 'automatic' if automatic else 'edits'
run = json.loads(Path(folder+'.json').read_text())
rows = run['results']
assert not run['external'] and [x['i'] for x in rows] == list(range(15))
for i, row in enumerate(rows):
    if not automatic:
        assert row['stops'] == (.30 if i == 0 else 0)
    if row['stops']:
        assert row['dr'] == 100
        if color:
            assert row['current'] < row['old'] and abs(row['afterY'] - row['beforeY']) < 1e-8
        else:
            assert row['afterY'] < row['beforeY']
    assert row['afterY'] <= row['beforeY'] + (1e-8 if color else 0)
    if i == 0:
        assert row['afterY'] <= row['neuralY']
    if not row['stops']:
        assert Path(f'{folder}/{i}-1.png').read_bytes() == Path(f'{baseline}/{i}-1.png').read_bytes()
    assert Path(f'{folder}/{i}-0.png').read_bytes() == Path(f'{baseline}/{i}-1.png').read_bytes()
    assert Path(f'{folder}/{i}-2.png').read_bytes() == Path(f'{baseline}/{i}-2.png').read_bytes()

if shadows:
    # Check display quantization independently of the app's float scores.
    import numpy as np
    from PIL import Image

    def decoded_rgb(path):
        with Image.open(path) as image:
            rgb = np.asarray(image.convert('RGB'), dtype=np.float64) / 255
        linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055)**2.4)
        return linear

    def decoded_luma(path):
        return decoded_rgb(path) @ np.array([.2126, .7152, .0722])

    for i, row in enumerate(rows):
        if not row['stops']:
            continue
        target = decoded_luma(f'{folder}/{i}-2.png')
        before = abs(decoded_luma(f'{folder}/{i}-0.png') - target).mean()
        after = abs(decoded_luma(f'{folder}/{i}-1.png') - target).mean()
        assert after <= before
        if color:
            reference = decoded_rgb(f'{folder}/{i}-2.png')
            def score(path):
                return abs(decoded_rgb(path) - reference).mean()
            rgb_error = score(f'{folder}/{i}-1.png')
            assert rgb_error < score(f'{folder}/{i}-0.png')
            if i == 0:
                assert rgb_error <= score('edits/0-1.png')
        if i == 0:
            assert after <= abs(decoded_luma('edits/0-1.png') - target).mean()
        print(f'Photo {i+1} PNG luminance MAE {before:.7f} → {after:.7f}')

    manual = json.loads(Path('edits.json').read_text())['results'][0]
    if color:
        rows[0]['manualRGB'] = manual['current']
        assert rows[0]['current'] <= manual['current']
    rows[0]['manualY'] = manual['afterY']
    assert rows[0]['afterY'] <= manual['afterY']
    assert Path('edits/0-2.png').read_bytes() == Path(f'{folder}/0-2.png').read_bytes()

# Share the established private-gallery styles. No network or application dependencies.
header = Path('Adaptive.html').read_text().split('<header>')[0]
intro = ('Automatic exposure uses image brightness and the neural estimate. No saved edits are applied.'
         if automatic else 'Photo 1 has a manual +0.30-stop edit. All other previews retain the adaptive settings.')
page = """<header><h1>FujiApp <b>/</b> Exposure review</h1><small>PRIVATE · X100VI</small></header>
<p>INTRO Click an image to enlarge it.</p>
<nav></nav><section><strong id="frame"></strong><select aria-label="Compare against">
MANUAL<option value="neural">Original neural model</option><option value="auto">BASELINE</option>
</select></section><main></main>
<footer>Brightness error is measured against the Fuji reference in linear light. Lower is better. The private app used saved development frames. Results on new photos are unverified.</footer>
<script>
const rows=DATA,nav=document.querySelector('nav'),main=document.querySelector('main'),mode=document.querySelector('select')
let idx=0,zoom=-1
function show(i){
 idx=(i+rows.length)%rows.length
 const r=rows[idx], neural=mode.value==='neural', manual=mode.value==='manual' && r.manualY!==undefined
 if(mode.value==='manual'&&!manual)mode.value='auto'
 const option=mode.querySelector('option[value=manual]')
 if(option)option.disabled=r.manualY===undefined
 document.querySelector('#frame').textContent='Photo '+(idx+1)+' · DR'+r.dr+(r.stops?('FOLDER'==='color'?' · Color correction':'FOLDER'==='shadows'?' · Shadow lift':' · +'+r.stops.toFixed(3)+' stops'):' · unchanged')
 Array.from(nav.children).forEach((b,j)=>b.setAttribute('aria-pressed',String(j===idx)))
 main.classList.toggle('large',zoom>=0);main.replaceChildren()
 const titles=[manual?'Manual edit':neural?'Original neural':'BASELINE',r.stops?'LABEL':'Unchanged','Fuji reference']
 titles.forEach((title,j)=>{
 if(zoom>=0&&j!==zoom)return
 const f=document.createElement('figure'),c=document.createElement('figcaption'),a=new Image()
 const score=j===0?(manual?r.manualY:neural?r.neuralY:r.beforeY):r.afterY
 const rgb=j===0?(manual?r.manualRGB:neural?undefined:r.old):r.current
 c.textContent=title+(j===2?'':' · Brightness '+score.toFixed(6)+('FOLDER'==='color'&&rgb!==undefined?' · RGB '+rgb.toFixed(6):''))
 if(j===1)c.className='accent'
 a.alt=title;a.src=manual&&j===0?'edits/0-1.png':(neural&&j===0?'corrected':'FOLDER')+'/'+idx+'-'+j+'.png'
 a.onclick=()=>{zoom=zoom===j?-1:j;show(idx)}
 f.append(c,a);main.append(f)})}
rows.forEach((r,i)=>{const b=document.createElement('button');b.textContent=i<12?String(i+1):['DR200','DR400 K','DR400 Auto'][i-12];b.onclick=()=>show(i);nav.append(b)})
document.onkeydown=e=>{if(e.target===mode)return;if(e.key==='ArrowLeft')show(idx-1);if(e.key==='ArrowRight')show(idx+1);if(e.key==='Escape'){zoom=-1;show(idx)}}
mode.onchange=()=>show(idx);show(0)
</script></html>"""
if shadows:
    intro = 'Automatic shadow lift uses the same brightness rule for every photo. Photo 1 also has a manual comparison.'
if color:
    intro = 'Automatic color correction keeps the shadow lift. Compare photo 1 with the manual edit or switch to the previous automatic preview.'
    page = page.replace('Exposure review','Color review').replace('Brightness error is','Brightness and RGB errors are')
page = page.replace('MANUAL','<option value="manual">Manual edit</option>' if shadows else '')
page = page.replace('BASELINE','Previous automatic' if shadows else 'Previous adaptive')
page = page.replace('INTRO',intro).replace('LABEL','Automatic' if automatic else 'Edited').replace('FOLDER',folder)
Path('Color.html' if color else 'Shadows.html' if shadows else 'Automatic.html' if automatic else 'Exposure.html').write_text(header+page.replace('DATA',json.dumps(rows,allow_nan=False)))
