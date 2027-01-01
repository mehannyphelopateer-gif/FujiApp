// Route every request in memory. No server or persistent browser profile.
import {chromium} from 'playwright'
import assert from 'node:assert/strict'
import {readFile,writeFile} from 'node:fs/promises'
import {extname} from 'node:path'

const cases=JSON.parse(await readFile('cases.json'))
const perceptual=process.argv.includes('--perceptual')
const radial=process.argv.includes('--radial')
const dev=radial && process.argv.includes('--development')
assert.equal(cases.length,dev?15:20)
const browser=await chromium.launch({args:['--enable-unsafe-webgpu','--ignore-gpu-blocklist','--use-angle=metal']})
try{
 const page=await browser.newPage({serviceWorkers:'block'})
 const origin='http://127.0.0.1:8765'
 const mime={'.js':'application/javascript','.mjs':'application/javascript','.html':'text/html','.css':'text/css','.wasm':'application/wasm'}
 const results=[],errors=[]
 page.on('pageerror',e=>errors.push(e.message))
 await page.route('**/*',async route=>{
  const url=new URL(route.request().url())
  const p=url.pathname==='/'?'/index.html':url.pathname
  if(url.origin!==origin || !/^\/(index\.html|assets\/[\w.-]+|fixtures\/(?:[0-9]|1[0-9])-(input|target)\.bin)$/.test(p)){
   errors.push('Unexpected request')
   return route.abort()
  }
  const file=p.startsWith('/fixtures/')?p.slice(10):'color-site'+p
  await route.fulfill({body:await readFile(file),contentType:mime[extname(p)]||'application/octet-stream',headers:{'Cache-Control':'no-store'}})
 })
 await page.goto(origin)
 await page.getByText('Experimental Provia',{exact:true}).click()
 for(const {i,width,height,dr} of cases){
  assert.equal(i,results.length)
  await page.getByRole('button',{name:new RegExp('^'+(i+1)+' · DR'+dr)}).click()
  await page.waitForFunction(i=>document.querySelector('main [role=status]')?.textContent.startsWith('Failed')||
    JSON.parse(document.querySelector('[data-stats]')?.dataset.stats||'{}').i===i,i,{timeout:120000})
  const status=await page.locator('main [role=status]').textContent()
  if(status.startsWith('Failed'))throw Error(status)
  const stats=JSON.parse(await page.locator('[data-stats]').getAttribute('data-stats'))
  assert.equal(stats.backend,'webgpu/webgpu/webgpu')
  assert.equal(stats.scores.length,5)
  assert.ok(stats.scores.flat().every(Number.isFinite))
  assert.equal(await page.getByRole('slider').count(),0)
  if(radial){
   assert.deepEqual(stats.scores[3],[stats.beforeY,stats.old])
   if(dr!==100)assert.deepEqual(stats.scores[3],stats.scores[4])
  }else assert.ok(Math.abs(stats.beforeY-stats.afterY)<1e-8)
  assert.deepEqual(stats.scores[4],[stats.afterY,stats.current])
  if(!radial && !stats.stops)assert.deepEqual(stats.scores[2],stats.scores[4])
  if(perceptual && !process.argv.includes('--denoise') && !process.argv.includes('--aligned'))assert.ok(Math.abs(stats.beforeY-stats.afterY)<1e-8)
  for(const j of perceptual?[1,2,3,4,5]:radial?[1,3,4,5]:[0,1,2,3,4,5]){
   const data=await page.evaluate(({j,width,height})=>{
    const canvas=window.validationCanvases[j]
    if(canvas.width!==width||canvas.height!==height)throw Error('Canvas dimensions')
    return canvas.toDataURL('image/png').split(',')[1]
   },{j,width,height})
   await writeFile(i+'-'+j+'.png',Buffer.from(data,'base64'))
  }
  assert.deepEqual(errors,[])
  results.push(stats)
  console.log('WebGPU comparison complete',i+1)
 }
 await writeFile('scores.json',JSON.stringify(results))
}finally{await browser.close()}
