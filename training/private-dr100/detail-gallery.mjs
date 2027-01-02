// Synchronized development crops. Keep original PNGs on disk and let the
// browser display them at native resolution or an integer multiple.
import {readFile,writeFile} from 'node:fs/promises'
import {resolve} from 'node:path'
import {pathToFileURL} from 'node:url'
import {chromium} from 'playwright'
import assert from 'node:assert/strict'

const regions=process.argv.includes('--regions')
const edges=process.argv.includes('--edges')
const balanced=process.argv.includes('--relight')
const dir=resolve('checkpoints/private-fuji',regions?'regions-dev':edges?'edges-dev':balanced?'relight-dev':'guided-dev')
const rows=JSON.parse(await readFile(dir+'/scores.json'))
const delta=JSON.parse(await readFile(dir+'/display-color.json'))
assert.equal(rows.length,15)
assert.equal(delta.length,12)
const header=(await readFile(dir+'/../denoise-dev/Perceptual.html','utf8')).split('<header>')[0]
const html=header.replace('DR100 brightness','DR100 detail')+`
<style>
section>div{display:flex;gap:6px}figure{display:grid;grid-template-rows:5em auto}
canvas{width:100%;height:60vh;background:#090909;cursor:crosshair;border-radius:8px}
[hidden]{display:none}output{color:#bbb}
</style>
<header><h1>FujiApp <b>/</b> Fine detail</h1><small>PRIVATE · X100VI</small></header>
<p>Choose a photo. Click a detail in any image to center all three views there. Use the arrow keys to change photos.</p>
<nav></nav><section><strong></strong><output></output><div><button>Fit</button><button>100%</button><button>200%</button></div></section>
<main></main><footer>Development photos only. Lower errors indicate a closer match to the Fuji reference. Photos 13–15 check other dynamic ranges.</footer>
<script>
const rows=${JSON.stringify(rows.map(r=>r.scores))},delta=${JSON.stringify(delta)}
let index=0,scale=0,x=.5,y=.5
const main=document.querySelector('main'),nav=document.querySelector('nav')
const buttons=document.querySelectorAll('section button')
function draw(){
 buttons.forEach((b,i)=>b.setAttribute('aria-pressed',String(i===scale)))
 for(const a of main.querySelectorAll('img')){
  const c=a.nextElementSibling
  c.hidden=!scale
  a.hidden=!!scale
  if(!a.naturalWidth||!scale)continue
  c.width=c.clientWidth;c.height=c.clientHeight
  const ctx=c.getContext('2d')
  ctx.imageSmoothingEnabled=false
  ctx.drawImage(a,Math.round(c.width/2-x*a.naturalWidth*scale),Math.round(c.height/2-y*a.naturalHeight*scale),a.naturalWidth*scale,a.naturalHeight*scale)
 }
 document.querySelector('output').textContent=scale?'Center '+Math.round(x*100)+'% × '+Math.round(y*100)+'%':'Full frame'
}
function show(i){
 index=(i+rows.length)%rows.length
 x=y=.5
 document.querySelector('strong').textContent='Photo '+(index+1)
 Array.from(nav.children).forEach((b,j)=>b.setAttribute('aria-pressed',String(index===j)))
 main.replaceChildren()
 for(const j of [3,4,5]){
  const f=document.createElement('figure'),cap=document.createElement('figcaption'),a=new Image(),c=document.createElement('canvas')
  const title=[${regions?"'Edge correction'":edges?"'Balanced light'":balanced?"'Guided color'":"'Previous correction'"},index<12?${regions?"'Preview detail'":edges?"'Edge correction'":balanced?"'Balanced light'":"'Guided color'"}:'Unchanged','Fuji reference'][j-3]
  cap.textContent=title
  if(j<5){
   const [l,r]=rows[index][j]
   const stats=document.createElement('p')
   stats.textContent='Brightness '+l.toFixed(6)+' · RGB '+r.toFixed(6)+(delta[index]?' · ΔE00 '+delta[index][j-2].toFixed(3):'')
   cap.append(stats)
  }
  a.alt=c.ariaLabel=title
  a.onload=draw
  a.src=index+'-'+j+'.png'
  a.onclick=c.onclick=e=>{
   const el=e.currentTarget
   const s=scale||Math.min(el.clientWidth/a.naturalWidth,el.clientHeight/a.naturalHeight)
   x=Math.max(0,Math.min(1,(scale?x:.5)+(e.offsetX-el.clientWidth/2)/s/a.naturalWidth))
   y=Math.max(0,Math.min(1,(scale?y:.5)+(e.offsetY-el.clientHeight/2)/s/a.naturalHeight))
   scale=scale||1;draw()
  }
  f.append(cap,a,c);main.append(f)
 }
 draw()
}
buttons.forEach((b,i)=>b.onclick=()=>{scale=i;draw()})
rows.forEach((_,i)=>{const b=document.createElement('button');b.textContent=String(i+1);b.onclick=()=>show(i);nav.append(b)})
window.onresize=draw
document.onkeydown=e=>{if(e.key==='ArrowRight')show(index+1);if(e.key==='ArrowLeft')show(index-1);if(e.key==='Escape'){scale=0;draw()}}
show(0)
</script></html>`
const path=dir+'/Detail.html'
await writeFile(path,html)
const browser=await chromium.launch()
try{
 const p=await browser.newPage()
 const errors=[]
 p.on('pageerror',err=>errors.push(err))
 await p.goto(pathToFileURL(path).href)
 for(let i=0;i<15;i++){
  await p.locator('nav button').nth(i).click()
  assert.deepEqual(await p.locator('img').evaluateAll(xs=>Promise.all(xs.map(async x=>{await x.decode();return x.getAttribute('src')}))),[3,4,5].map(j=>i+'-'+j+'.png'))
  await p.locator('img').first().click()
  assert.equal(await p.locator('canvas:visible').count(),3)
  await p.getByText('200%',{exact:true}).click()
  await p.locator('canvas').nth(1).click()
  await p.keyboard.press('Escape')
  assert.equal(await p.locator('img:visible').count(),3)
 }
 assert.deepEqual(errors,[])
 console.log('Detail gallery passed')
}finally{await browser.close()}
