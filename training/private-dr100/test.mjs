import {chromium} from 'playwright'
import {createServer} from 'node:http'
import {readFile,writeFile,mkdir} from 'node:fs/promises'
import {extname} from 'node:path'
import assert from 'node:assert/strict'
const adaptive=process.argv.includes('--adaptive')
const plain=process.argv.includes('--source-color')
const output=adaptive?'adaptive':plain?'corrected':'browser'
const cases=JSON.parse(await readFile('cases.json'))
const mime={'.js':'application/javascript','.mjs':'application/javascript','.html':'text/html','.css':'text/css','.wasm':'application/wasm'}
const server=createServer(async(req,res)=>{
 try{
 const p=req.url==='/'?'/index.html':req.url
 if(req.headers.host!==server.address().address+':'+server.address().port||!/^\/(?:index\.html|assets\/[\w.-]+|fixtures\/(?:[0-9]|1[0-4])-(input|target)\.bin)$/.test(p))throw Error()
 const b=await readFile((p.startsWith('/fixtures/')?'.':(adaptive?'adaptive-site':plain?'corrected-site':'site'))+p)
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
 const stats=JSON.parse(await page.locator('[data-stats]').getAttribute('data-stats'))
 console.log(i,stats)
 if(adaptive){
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
 assert.deepEqual(external,[])
}finally{await browser.close();server.close()}
