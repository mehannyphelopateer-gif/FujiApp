// Development photos only. Use the private app's own render outputs.
import {chromium} from 'playwright'
import {readFile,writeFile} from 'node:fs/promises'
import {resolve} from 'node:path'
import {pathToFileURL} from 'node:url'
import assert from 'node:assert/strict'

const denoise=process.argv.includes('--denoise')
const aligned=process.argv.includes('--aligned')
const perceptual=denoise || aligned || process.argv.includes('--perceptual')
const dir=resolve('checkpoints/private-fuji',denoise?'denoise-dev':aligned?'aligned-dev':perceptual?'perceptual-dev':process.argv.includes('--response')?'response-dev':'radial-dev')
const rows=JSON.parse(await readFile(dir+'/scores.json'))
const cases=JSON.parse(await readFile(dir+'/cases.json'))
assert.equal(rows.length,15)
assert.deepEqual(cases.map(c=>c.dr),[...Array(12).fill(100),200,400,400])
const header=(await readFile(dir+'/../brightness/Adaptive.html','utf8')).split('<header>')[0]
const delta=perceptual?JSON.parse(await readFile(dir+'/display-color.json')):[]
const page=header+`<header><h1>FujiApp <b>/</b> ${perceptual?'Perceptual color':'Lens shading'}</h1><small>PRIVATE · X100VI</small></header>
<p>${perceptual?'Compare the new color with the last calibration or the earlier automatic version. Lower ΔE00 indicates a closer color match.':'Compare the calibrated preview with the previous automatic version or the original neural model.'} Click a photo to enlarge it.</p>
<nav></nav><section><strong></strong><select aria-label="Compare against">${perceptual?'<option value="3">Prior calibration</option><option value="2">Earlier automatic</option>':'<option value="3">Previous automatic</option><option value="1">Original neural</option>'}</select></section>
<main></main><footer>Development photos only. Lower brightness and RGB errors indicate a closer match to the Fuji reference. The last three photos check other dynamic ranges.</footer>
<script>
const delta=${JSON.stringify(delta)}
const rows=${JSON.stringify(rows.map(r=>r.scores))},dr=${JSON.stringify(cases.map(c=>c.dr))}
const nav=document.querySelector('nav'),mode=document.querySelector('select'),main=document.querySelector('main')
let index=0,zoom=-1
function show(i){
 index=(i+rows.length)%rows.length
 document.querySelector('strong').textContent='Photo '+(index+1)+' · DR'+dr[index]
 Array.from(nav.children).forEach((b,j)=>b.setAttribute('aria-pressed',String(index===j)))
 main.replaceChildren()
 main.classList.toggle('large',zoom>=0)
 ;[+mode.value,4,5].forEach((stage,j)=>{
  if(zoom>=0&&zoom!==j)return
  const f=document.createElement('figure'),c=document.createElement('figcaption'),a=new Image()
  const title=[mode.selectedOptions[0].textContent,dr[index]===100?'Calibrated':'Unchanged','Fuji reference'][j]
  const score=rows[index][stage]
  c.textContent=title+(score?' · Brightness '+score[0].toFixed(6)+' · RGB '+score[1].toFixed(6):'')
  if(delta[index] && score)c.textContent+=' · ΔE00 '+delta[index][stage-2].toFixed(3)
  if(j===1)c.className='accent'
  a.alt=title
  a.src=index+'-'+stage+'.png'
  a.onclick=()=>{zoom=zoom===j?-1:j;show(index)}
  f.append(c,a);main.append(f)
 })
}
rows.forEach((_,i)=>{const b=document.createElement('button');b.textContent=String(i+1);b.onclick=()=>show(i);nav.append(b)})
document.onkeydown=e=>{if(e.key==='Escape'){zoom=-1;show(index)}else if(e.target!==mode){if(e.key==='ArrowLeft')show(index-1);if(e.key==='ArrowRight')show(index+1)}}
mode.onchange=()=>show(index);show(0)
</script></html>`
const path=dir+(perceptual?'/Perceptual.html':'/Calibration.html')
await writeFile(path,page)
const browser=await chromium.launch()
try{
 const p=await browser.newPage()
 await p.goto(pathToFileURL(path).href)
 for(const mode of ['3',perceptual?'2':'1']){
  await p.locator('select').selectOption(mode)
  for(let i=0;i<15;i++){
   await p.locator('nav button').nth(i).click()
   assert.deepEqual(await p.locator('img').evaluateAll(imgs=>Promise.all(imgs.map(async a=>{await a.decode();return a.getAttribute('src')}))),[mode,4,5].map(j=>i+'-'+j+'.png'))
  }
 }
 await p.locator('img').nth(1).click()
 assert.equal(await p.locator('img').count(),1)
 await p.keyboard.press('Escape')
 assert.equal(await p.locator('img').count(),3)
 console.log('Gallery passed')
}finally{await browser.close()}
