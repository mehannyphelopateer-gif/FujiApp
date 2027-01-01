import {response} from './radial.ts'
import {cleanLight,refineColor,sampleColor} from './perceptual.ts'
import assert from 'node:assert/strict'
import test from 'node:test'

function solid(red,green,blue){
 const v=new Float32Array(45)
 v.fill(red,0,15); v.fill(green,15,30); v.fill(blue,30)
 return {width:5,height:3,data:v}
}

test('luminance and gamut survive saturated and neutral colors',()=>{
 for(const value of [0,.001,.18,.5,.99,1]){
  const base=solid(value,value,value)
  for(const color of [solid(1,0,1),solid(0,1,0),solid(0,0,1),base]){
   const {data}=refineColor(base,color,100,'G')
   assert.ok(data.every(v=>v>=0 && v<=1))
   for(let i=0;i<15;i++){
    const y=.2126*data[i]+.7152*data[i+15]+.0722*data[i+30]
    assert.ok(Math.abs(y-value)<1e-7)
   }
  }
 }
})

test('no row wrap, invalid samples rejected and other modes bypassed',()=>{
 const base=solid(.05,.05,.05),color=structuredClone(base)
 color.data[4]=.12
 const result=refineColor(base,color,100,'G')
 assert.equal(result.data[5],base.data[5])
 assert.ok(result.data[3]>base.data[3])
 for(const [dr,k] of [[200,'G'],[400,'W'],[100,'P']])
  assert.equal(refineColor(base,color,dr,k),base)
 assert.throws(()=>refineColor(base,{...color,width:2},100,'G'))
 color.data[0]=NaN
 assert.throws(()=>refineColor(base,color,100,'G'))
})

test('subpixel interpolation respects both axes, image edges and the control modes',()=>{
 const gray=solid(0,0,0)
 for(let i=0;i<45;i++)gray.data[i]=(i%15)/16
 const v=sampleColor(gray,gray,[.25,.5],100,'G')
 assert.equal(v.data[0],2.75/16)
 assert.equal(v.data[4],6.5/16)
 assert.equal(v.data[14],14/16)
 assert.equal(sampleColor(gray,gray,[-.25,-.5],100,'G').data[0],0)
 assert.equal(sampleColor(gray,gray,[0,0],200,'G'),gray)
 assert.throws(()=>sampleColor(gray,gray,[1,1],100,'G'))
 assert.throws(()=>sampleColor(gray,gray,[NaN,0],100,'G'))
 assert.deepEqual(sampleColor(solid(1,1,1),solid(1,0,1),[0,0],100,'G'),solid(1,1,1))
})

test('light smoothing reduces small fluctuations without shifting strong edges',()=>{
 const base=solid(.25,.25,.25)
 for(let i=0;i<45;i++){
  if(i%5>=3)base.data[i]=1
  if(i%15===6)base.data[i]=.26
 }
 const result=cleanLight(base,base,100,'G')
 assert.ok(result.data[6]<.26 && result.data[6]>.25)
 assert.equal(result.data[3],1)
 // Less than one millionth linear change on the dark side of the step.
 assert.ok(Math.abs(result.data[2]-.25)<1e-6)
 assert.equal(result.data[0],.25)
 assert.ok(result.data[1]>.25)
 assert.equal(result.data[0],result.data[10])
 assert.deepEqual(cleanLight(solid(.96,.96,.96),solid(1,0,0),100,'G'),solid(.96,.96,.96))
 assert.equal(result.data[1],result.data[11])
 assert.equal(cleanLight(base,base,100,'P'),base)
 assert.equal(cleanLight(base,base,200,'G'),base)
 assert.throws(()=>cleanLight(base,{...base,width:1},100,'G'))
})

test('normalized color terms use source light and vanish on neutral pixels',()=>{
 const knots=Array.from({length:16},(_,i)=>i/15)
 const b=Array.from({length:69},()=>[0,0,0])
 const gray=solid(.1,.1,.1),raw=solid(.4,.2,.1)
 for(let k=51;k<69;k++)b[k][k%3]=.01
 assert.deepEqual(response(gray,raw,100,'G',knots,b),gray)
 const y=.2126*.4+.7152*.2+.0722*.1
 const v=response(raw,gray,100,'G',knots,b).data
 for(const i of [0,7]){
  const radius=i===0?1:0
  for(const [c,value] of [.4,.2,.1].entries()){
   const d=value-y,h=d/(y+.02)
   const expected=value+.01*(h+h*d+h*h+h*radius+h*d*radius+h*h*d)
   assert.ok(Math.abs(v[15*c+i]-expected)<1e-7)
  }
 }
 assert.throws(()=>response(raw,gray,100,'G',knots,b.slice(0,68)))
})
