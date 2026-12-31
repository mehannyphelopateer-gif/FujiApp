import assert from 'node:assert/strict'
import test from 'node:test'
import {autoStops,editKey,expose,shadowColor,roundLuminance} from './exposure.ts'

const ramp = Float32Array.from({length:257},(_,i)=>i/256)
const raw = {width:ramp.length,height:1,data:new Float32Array([...ramp,...ramp.map(v=>v/2),...ramp.map(v=>v/4)])}

test('zero is an exact no-op and editing never mutates the source',()=>{
 const original=raw.data.slice()
 assert.equal(expose(raw,0),raw)
 for(const value of [-1,-.3,.3,1]){
  const data=expose(raw,value).data
  assert.ok(data.every(v=>Number.isFinite(v)&&v>=0&&v<=1))
  assert.equal(data[0],0)
  assert.equal(data[256],1)
  for(let i=1;i<257;i++){
   assert.ok(data[i]>data[i-1])
   assert.equal(data[i+257],data[i]/2)
   assert.equal(data[i+514],data[i]/4)
  }
 }
 assert.deepEqual(raw.data,original)
})

test('malformed values fail and the stored adjustment is specific to the frame',async()=>{
 for(const v of [NaN,Infinity,-2,1.1])assert.throws(()=>expose(raw,v))
 const copy=structuredClone(raw)
 assert.equal(await editKey(copy),await editKey(raw))
 copy.data[0]=.01
 assert.notEqual(await editKey(copy),await editKey(raw))
})

test('automatic lift follows exposure and confidence continuously',()=>{
 const gray=v=>({width:3,height:2,data:new Float32Array(18).fill(v)})
 const model=gray(.25)
 const meter=(value,w=1/3)=>autoStops(gray(value),model,w)
 assert.equal(meter(0),0)
 assert.equal(meter(.02),.5)
 assert.equal(meter(.2),0)
 assert.equal(meter(.15,0),0)
 assert.equal(meter(.15,1/6),meter(.15)/4)
 assert.ok(meter(.10)>meter(.15) && meter(.15)>meter(.17))
 assert.ok(meter(.17999)<.0001)
 assert.equal(autoStops(gray(.12),gray(.10),1/3),0)
 assert.ok(Math.abs(autoStops(gray(.10),gray(.11),1/3)-Math.log2(1.1))<1e-6)
 assert.throws(()=>meter(NaN))
 assert.throws(()=>meter(.1,1))
 assert.throws(()=>autoStops(raw,model,1/3))
})

test('shadow lift is monotone, hue preserving and bounded by half a stop',()=>{
 assert.equal(expose(raw,0,true),raw)
 const limit=expose(raw,.5).data
 for(const stops of [.01,.1,.2,.4,.5]){
  const lifted=expose(raw,stops,true).data
  const prior=expose(raw,stops).data
  assert.equal(lifted[0],0)
  assert.equal(lifted[256],1)
  for(let i=1;i<257;i++){
   assert.ok(lifted[i]>lifted[i-1])
   assert.ok(lifted[i]>=prior[i] && lifted[i]<=limit[i])
   assert.equal(lifted[i+257],lifted[i]/2)
   assert.equal(lifted[i+514],lifted[i]/4)
  }
 }
})

test('metering stays stable after small crops and near the gray boundary',()=>{
 function render(width,offset=0){
  const data=Float32Array.from({length:width*3},(_,i)=>.04+.16*((i%width)+offset)/1000)
  const input={width,height:1,data}
  const prediction={...input,data:data.map(v=>v*1.1)}
  return expose(input,autoStops(input,prediction,1/3),true).data
 }
 const full=render(1000),crop=render(980,10)
 for(let i=0;i<980;i++)assert.ok(Math.abs(full[i+10]-crop[i])<1e-6)
 const gray=v=>({width:1,height:1,data:Float32Array.of(v,v,v)})
 for(const value of [0,.001,.17999,.18,.9]){
  const frame=gray(value)
  const result=expose(frame,autoStops(frame,gray(.95),1/3),true)
  assert.ok(Math.abs(result.data[0]-value)<.0005)
 }
})

test('color follows the lift and holds luminance through gamut compression',()=>{
 const lifted=expose(raw,.2,true)
 const luma=(data,i)=>.2126*data[i]+.7152*data[i+257]+.0722*data[i+514]
 assert.equal(shadowColor(raw,raw,raw),raw)
 for(const rgb of [[-.8,1.4,.5],[1,0,0],[0,0,1],[.5,.5,.5]]){
  const model={...raw,data:Float32Array.from(raw.data,(_,i)=>rgb[Math.floor(i/257)])}
  const result=shadowColor(raw,lifted,model)
  assert.ok(result.data.every(v=>v>=0 && v<=1))
  assert.notDeepEqual(result.data,lifted.data)
  for(let i=0;i<257;i++)assert.ok(Math.abs(luma(result.data,i)-luma(lifted.data,i))<1e-7)
 }
 assert.throws(()=>shadowColor(raw,lifted,{...raw,width:2}))
 assert.throws(()=>shadowColor(raw,lifted,{...raw,data:raw.data.map(()=>NaN)}))
})

test('display rounding reduces luminance error within adjacent sRGB codes',()=>{
 const frame=expose(raw,.15,true)
 const linear=v=>v<=.04045?v/12.92:((v+.055)/1.055)**2.4
 const levels=Array.from({length:256},(_,i)=>linear(i/255))
 const code=v=>255*(v<=.0031308?12.92*v:1.055*v**(1/2.4)-.055)
 const pixels=Uint8ClampedArray.from({length:4*257},(_,i)=>
  i%4===3?255:Math.round(code(frame.data[(i>>2)+257*(i%4)])))
 const rounded=pixels.slice()
 roundLuminance(frame,rounded)
 assert.notDeepEqual(pixels,rounded)
 for(let i=0;i<257;i++){
  let before=0,after=0
  for(const [c,w] of [.2126,.7152,.0722].entries()){
   const target=frame.data[i+257*c]
   const v=rounded[4*i+c]
   assert.ok(Math.abs(code(target)-v)<1)
   before+=w*(target-levels[pixels[4*i+c]])
   after+=w*(target-levels[v])
  }
  assert.equal(rounded[4*i+3],255)
  assert.ok(Math.abs(after)<=Math.abs(before)+1e-12)
 }
})
