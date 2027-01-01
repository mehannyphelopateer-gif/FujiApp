import assert from 'node:assert/strict'
import test from 'node:test'
import {guideColor} from './detail.ts'
import {refineColor,cleanLight} from './perceptual.ts'

const width=21,height=17,n=width*height
function frame(pixel){
 const data=new Float32Array(3*n)
 for(let i=0;i<n;i++){
  const [y,c]=pixel(i%width,Math.floor(i/width))
  data[i]=y+c
  data[i+n]=y-c*.2126/.7152
  data[i+2*n]=y
 }
 return {width,height,data}
}
const luma=(f,i)=>.2126*f.data[i]+.7152*f.data[i+n]+.0722*f.data[i+2*n]

test('guided color follows a fine boundary at fixed luminance',()=>{
 const f=frame(x=>x<10?[.16,-.014]:[.2,.014])
 const a=refineColor(f,f,100,'G'),b=guideColor(f,f,a,100,'G')
 const span=t=>t.data[10]-t.data[9]
 assert.ok(span(b)>span(a))
 assert.ok(span(b)<=span(f))
 for(let i=0;i<n;i++)assert.ok(Math.abs(luma(b,i)-luma(f,i))<1e-7)
})

test('flat fields, controls and gamut are protected',()=>{
 const f=frame(()=>[.4,0]),v=frame(x=>[x/(width-1),0])
 assert.deepEqual(guideColor(f,f,f,100,'G'),f)
 for(const [dr,kind] of [[200,'G'],[400,'G'],[100,'W']]){
  assert.equal(guideColor(f,f,v,dr,kind),v)
  assert.equal(cleanLight(f,v,dr,kind,true),f)
 }
 const c=frame((x,y)=>[.5,(x+y)%2?.5:-.5])
 const b=cleanLight(v,guideColor(v,c,refineColor(v,c,100,'G'),100,'G'),100,'G',true)
 assert.ok(b.data.every(x=>x>=0 && x<=1))
 assert.throws(()=>guideColor(v,{...c,width:4},v,100,'G'))
})

test('coherent low contrast texture is preserved better than by the earlier noise filter',()=>{
 const f=frame((x,y)=>[.18+((x+y)%2)*.004,0])
 const a=cleanLight(f,f,100,'G'),b=cleanLight(f,f,100,'G',true)
 const i=width*8+8
 const span=x=>x.data[i+1]-x.data[i]
 assert.ok(span(b)>span(a))
 assert.ok(span(b)<=span(f))
})
