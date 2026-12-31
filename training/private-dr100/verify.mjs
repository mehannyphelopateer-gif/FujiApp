import {chromium} from 'playwright'
import assert from 'node:assert/strict'
const color=process.argv.includes('--color')
const shadows=color || process.argv.includes('--shadows')
const automatic=shadows || process.argv.includes("--auto-exposure")
const edits=automatic || process.argv.includes('--edits')
const adaptive=process.argv.includes('--adaptive')
const browser=await chromium.launch()
try {
 const p=await browser.newPage()
 await p.goto(new URL(color?'Color.html':shadows?'Shadows.html':automatic?'Automatic.html':edits?'Exposure.html':adaptive?'Adaptive.html':'FujiApp.html',import.meta.url).href)
 assert.match(await p.locator('strong').innerText(),(edits||adaptive)?/Photo 1 /:/Photo 9 /)
 if(color)assert.match(await p.locator('figcaption').first().innerText(),/Manual edit .* RGB /)
 if(shadows){
  assert.equal(await p.locator('img').first().getAttribute('src'),'edits/0-1.png')
  await p.locator('img').evaluateAll(imgs=>Promise.all(imgs.map(im=>im.decode())))
  await p.locator('nav button').nth(1).click()
  assert.equal(await p.locator('select').inputValue(),'auto')
  assert.equal(await p.locator('img').first().getAttribute('src'),color?'color/1-0.png':'shadows/1-0.png')
 }
 for(const mode of (edits?['neural','auto']:adaptive?['adaptive','plain','new']:['plain','new'])){
  await p.locator('nav button').first().click()
  await p.locator('select').selectOption(mode)
  for(let i=0;i<15;i++){
   await p.locator('nav button').nth(i).click()
   const result=await p.locator('img').evaluateAll(async imgs=>Promise.all(imgs.map(async im=>{await im.decode();return Math.max(im.naturalWidth,im.naturalHeight)})))
   assert.deepEqual(result,[1536,1536,1536])
  }
 }
 await p.locator('img').nth(1).click()
 assert.equal(await p.locator('img').count(),1)
 await p.keyboard.press('Escape')
 assert.equal(await p.locator('img').count(),3)
 console.log('All gallery modes and zoom passed')
}finally{await browser.close()}
