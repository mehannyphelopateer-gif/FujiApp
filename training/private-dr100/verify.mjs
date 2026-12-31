import {chromium} from 'playwright'
import assert from 'node:assert/strict'
const browser=await chromium.launch()
try {
 const p=await browser.newPage()
 await p.goto(new URL('FujiApp.html',import.meta.url).href)
 assert.match(await p.locator('strong').innerText(),/Photo 9 /)
 for(const mode of ['plain','new']){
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
 console.log('All 90 images, both modes, and zoom passed')
}finally{await browser.close()}
