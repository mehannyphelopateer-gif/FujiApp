import assert from 'node:assert/strict'
import test from 'node:test'
import {autoStops,editKey,expose} from './exposure.ts'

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
