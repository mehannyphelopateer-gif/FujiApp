import {chromium} from 'playwright'
import {createServer} from 'node:http'
import {readFile,writeFile,mkdir} from 'node:fs/promises'
import {extname} from 'node:path'
import assert from 'node:assert/strict'
const edits=process.argv.includes('--edits')
const color=process.argv.includes('--color')
const shadows=color || process.argv.includes('--shadows')
const automatic=shadows || process.argv.includes('--auto-exposure')
if(automatic && edits)throw Error('Choose one exposure mode')
const adaptive=automatic || edits || process.argv.includes('--adaptive')
const plain=process.argv.includes('--source-color')
const output=color?'color':shadows?'shadows':automatic?'automatic':edits?'edits':adaptive?'adaptive':plain?'corrected':'browser'
const cases=JSON.parse(await readFile('cases.json'))
const mime={'.js':'application/javascript','.mjs':'application/javascript','.html':'text/html','.css':'text/css','.wasm':'application/wasm'}
const server=createServer(async(req,res)=>{
 try{
 const p=req.url==='/'?'/index.html':req.url
 if(req.headers.host!==server.address().address+':'+server.address().port||!/^\/(?:index\.html|assets\/[\w.-]+|fixtures\/(?:[0-9]|1[0-4])-(input|target)\.bin)$/.test(p))throw Error()
 const b=await readFile((p.startsWith('/fixtures/')?'.':(color?'color-site':shadows?'shadow-site':automatic?'auto-site':edits?'edits-site':adaptive?'adaptive-site':plain?'corrected-site':'site'))+p)
 res.writeHead(200,{'Content-Type':mime[extname(p)]||'application/octet-stream','Cache-Control':'no-store','Cross-Origin-Resource-Policy':'same-origin','Content-Security-Policy':"default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; worker-src 'self' blob:; frame-ancestors 'none'"})
 res.end(b)
 }catch{res.writeHead(404);res.end()}
})
await new Promise(r=>server.listen(0,'127.0.0.1',r))
const url='http://127.0.0.1:'+server.address().port
const browser=await chromium.launch({headless:true,args:["--enable-unsafe-webgpu","--ignore-gpu-blocklist","--use-angle=metal"]})
try{
 const page=await browser.newPage({viewport:{width:1440,height:960}})
 const external=[]
 await page.route('**/*',route=>{const u=route.request().url(); if(new URL(u).origin===url)return route.continue();external.push(u);return route.abort()})
 page.on('pageerror',e=>console.error(e.message))
 page.on('console',m=>{if(['error','warning'].includes(m.type()))console.log(m.text().slice(0,200))})
 await page.goto(url)
 await page.getByText('Experimental Provia',{exact:true}).click()
 await page.waitForSelector('canvas[aria-label="Brightness correction"]',{state:'attached',timeout:12000})
 assert.ok(await page.locator('main').evaluate(el=>getComputedStyle(el).backgroundColor!=='' && document.styleSheets.length>0)); const ref=JSON.parse(await readFile(adaptive?'adaptive-native.json':'native.json'));const results=[]
 await mkdir(output,{recursive:true})
 for(const c of cases){
 const i=c.i
 await page.getByRole('button',{name:new RegExp('^'+(i+1)+' · DR')}).click()
 await page.waitForFunction(i=>document.querySelector('main [role=status]')?.textContent.startsWith('Failed')||JSON.parse(document.querySelector('[data-stats]')?.dataset.stats||'{}').i===i,i,{timeout:120000})
 const status=await page.locator('main [role=status]').textContent()
 if(status.startsWith('Failed'))throw Error(status)
 const slider=page.getByRole('slider')
 if(edits){
  assert.equal(await slider.count(),c.dr===100?1:0)
  if(!i){
   assert.equal(await slider.inputValue(),'0')
   for(let step=0;step<6;step++)await slider.press('ArrowRight')
   assert.equal(Number(await slider.inputValue()),0.30)
  }
 }
 const stats=JSON.parse(await page.locator('[data-stats]').getAttribute('data-stats'))
 console.log(i,stats)
 if(automatic){
  assert.equal(await slider.count(),0)
  if(shadows){
   const prior=JSON.parse(await readFile(color?'shadows.json':'automatic.json')).results[i]
   assert.equal(stats.beforeY,prior.afterY)
   assert.equal(stats.old,prior.current)
   if(color){
    assert.ok(Math.abs(stats.beforeY-stats.afterY)<1e-8)
    if(i===0)assert.ok(stats.current<=JSON.parse(await readFile('edits.json')).results[i].current)
   }
   if(i===0)assert.ok(stats.afterY<=JSON.parse(await readFile('edits.json')).results[i].afterY)
  }else assert.ok(Math.abs(stats.beforeY-ref[i].after.luma)<1e-6)
  assert.ok(stats.afterY<=stats.beforeY+(color?1e-8:0) && stats.current<=stats.old)
  if(i===0)assert.ok(stats.afterY<=stats.neuralY && stats.stops>0)
  if(c.dr!==100 || ref[i].same)assert.equal(stats.stops,0)
 } else if(edits){
  assert.ok(Math.abs(stats.beforeY-ref[i].after.luma)<1e-6)
  assert.equal(stats.stops,i===0?0.30:0)
  if(i===0){
   assert.ok(stats.afterY<=stats.neuralY && stats.current<stats.old)
   assert.ok(Math.abs(stats.neuralY-0.01836232835)<1e-6)
  }else{
   assert.equal(stats.beforeY,stats.afterY)
   assert.equal(stats.old,stats.current)
  }
 } else if(adaptive){
  const {before,after,weight,same}=ref[i]
  assert.ok(Math.abs(stats.old-before.l1)<1e-6 && Math.abs(stats.current-after.l1)<1e-6)
  assert.ok(Math.abs(stats.beforeY-before.luma)<1e-6 && Math.abs(stats.afterY-after.luma)<1e-6)
  assert.ok(Math.abs(stats.weight-weight)<1e-5)
  if(c.dr===100 && ![8,10].includes(i)) assert.ok(stats.afterY<stats.beforeY)
  else assert.ok(same && stats.weight===0 && stats.afterY===stats.beforeY)
 } else {
  assert.ok(Math.abs(stats.old-ref[i].old.l1)<0.00001)
  assert.ok(Math.abs(stats.current-(c.dr===100?ref[i][plain?'plain':'new']:ref[i].old).l1)<1e-6)
 }
 if(c.dr===100)assert.ok(stats.current < stats.identity)
 else assert.equal(stats.old,stats.current)
 const canvases=page.locator('main canvas')
 assert.equal(await canvases.count(),3);assert.equal(stats.unchanged,c.dr!==100)
 for(let j=0;j<3;j++){
 const data=await canvases.nth(j).evaluate(a=>a.toDataURL('image/png').split(',')[1])
 assert.ok(data.length>50000)
 await writeFile(output+'/'+i+'-'+j+'.png',Buffer.from(data,'base64'))
 }
 if(edits || automatic){
  const prior=await readFile((color?'shadows/':shadows?'automatic/':'adaptive/')+i+'-1.png')
  for(const j of (stats.stops?[0]:[0,1])){
   assert.ok(prior.equals(await readFile(output+'/'+i+'-'+j+'.png')), 'Automatic PNG changed for photo '+(i+1))
  }
 }
 if(adaptive && ref[i].same){
  assert.deepEqual(await readFile(output+'/'+i+'-0.png'),await readFile(output+'/'+i+'-1.png'))
  if(c.dr===100)assert.deepEqual(await readFile(output+'/'+i+'-1.png'),await readFile('corrected/'+i+'-1.png'))
 }
 if(!i){
 await canvases.nth(1).click()
 assert.equal(await page.locator('main canvas:visible').count(),1)
 await canvases.nth(1).click()
 assert.equal(await page.locator('main canvas:visible').count(),3)
 }
 await page.screenshot({path:output+'/'+i+'.png'})
 results.push({...c,...stats})
 await writeFile(output+'.json',JSON.stringify({results,external},null,2))
 }
 if(edits){
  await page.reload()
  await page.getByRole('button',{name:/^1 · DR/}).click()
  const slider=page.getByRole('slider')
  await slider.waitFor({timeout:120000})
  assert.equal(Number(await slider.inputValue()),.30)
  const panel=page.locator('[data-stats]')
  const readStats=async()=>JSON.parse(await panel.getAttribute('data-stats'))
  assert.ok((await readStats()).afterY<=results[0].neuralY)
  await page.getByRole('button',{name:'Reset to automatic'}).click()
  assert.equal((await readStats()).afterY,results[0].beforeY)
  for(let step=0;step<6;step++)await slider.press('ArrowRight')
  assert.equal((await readStats()).afterY,results[0].afterY)
  console.log('Reload, reset, and reapply passed')
 }
 assert.deepEqual(external,[])
}finally{await browser.close();server.close()}
