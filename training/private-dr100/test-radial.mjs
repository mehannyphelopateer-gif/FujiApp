import assert from 'node:assert/strict'
import test from 'node:test'
import {calibrate,response} from './radial.ts'

const frame={width:5,height:3,data:new Float32Array(45).fill(.5)}
const weights=()=>Array.from({length:25},()=>[0,0,0])

test('other capture modes pass through and invalid inputs fail',()=>{
 for(const [dr,kind] of [[100,'W'],[100,'P'],[200,'G'],[400,'G']])
  assert.equal(calibrate(frame,dr,kind,[]),frame)
 assert.throws(()=>calibrate(frame,100,'G',[]))
 assert.throws(()=>calibrate({...frame,width:1},100,'G',weights()))
 const b=weights()
 b[0][1]=NaN
 assert.throws(()=>calibrate(frame,100,'G',b))
})

test('radius respects aspect ratio and reflection symmetry without changing input',()=>{
 const b=weights()
 b[7]=[1,1,1]
 const result=calibrate(frame,100,'G',b)
 for(let c=0;c<3;c++){
  const d=result.data.subarray(c*15)
  assert.equal(d[0],.75)
  assert.equal(d[0],d[14])
  assert.equal(d[7],.5)
  assert.ok(Math.abs(d[5]-(.5+.25*25/34))<1e-7)
  assert.ok(Math.abs(d[2]-(.5+.25*9/34))<1e-7)
 }
 assert.ok(frame.data.every(v=>v===.5))
})

test('black and white remain fixed, strong corrections stay in gamut',()=>{
 const b=weights()
 b[6]=[10,-10,0]
 for(const v of [0,1]){
  const input={...frame,data:new Float32Array(45).fill(v)}
  assert.deepEqual(calibrate(input,100,'G',b).data,input.data)
 }
 const out=calibrate(frame,100,'G',b).data
 assert.deepEqual([out[0],out[15],out[30]],[1,0,.5])
})

test('source response uses the source curve and preview channels independently',()=>{
 const knots=Array.from({length:16},(_,i)=>i/15)
 const b=Array.from({length:51},()=>[0,0,0])
 const auto={...frame,data:new Float32Array(45).fill(.25)}
 assert.equal(response(frame,auto,200,'G',knots,b),auto)
 assert.equal(response(frame,auto,100,'W',knots,b),auto)
 assert.deepEqual(response(frame,auto,100,'G',knots,b),frame)
 b[7][0]=.25
 b[22][1]=.25
 b[42][2]=1
 const d=response(frame,auto,100,'G',knots,b).data
 assert.equal(d[7],.625)
 assert.equal(d[15],.625)
 assert.equal(d[22],.5)
 assert.equal(d[30],.75)
 assert.throws(()=>response(frame,auto,100,'G',knots.slice(1),b))
 assert.throws(()=>response(frame,auto,100,'G',knots,b.slice(1)))
})
