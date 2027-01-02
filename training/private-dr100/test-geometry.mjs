import test from 'node:test'
import assert from 'node:assert/strict'
import {sampleGeometry,guideDetail,shadowDetail,roundShadows} from './geometry.ts'

const width=96,height=128,n=width*height
const frame={width,height,data:Float32Array.from({length:3*n},(_,i)=>(i%width)/width)}
const fallback={...frame,data:new Float32Array(3*n)}
const identity=[0,0,0,0,0,0]

test('untrusted geometry and unsupported frames retain the prior output',()=>{
  for(const c of [[],[Infinity,0,0,0,0,0],[3,0,0,0,0,0],[0,0,0,0,-30,10]])
    assert.equal(sampleGeometry(frame,fallback,c),fallback)
  assert.equal(sampleGeometry(frame,frame,identity),frame)
})

test('resampling alone is exact and a translation samples the original only once',()=>{
  assert.deepEqual(sampleGeometry(frame,fallback,identity),frame)
  const moved=sampleGeometry(frame,fallback,[.5,0,0,0,0,0])
  for(let i=0;i<3*n;i++){
    const end=i%width===width-1
    assert.ok(moved.data[i]>=frame.data[i] && moved.data[i]<=frame.data[end?i:i+1])
    if(i%width===30)assert.ok(Math.abs(moved.data[i]-30.5/width)<1e-6)
  }
})


test('a uniform guide offset cannot recolor or relight a uniform frame',()=>{
  const f={...frame,data:new Float32Array(3*n).fill(.25)}
  const data=new Float32Array(3*n)
  data.fill(70,0,n)
  data.fill(1,2*n)
  const g=guideDetail(f,{...frame,data},f)
  assert.ok(g.data.every(x=>Math.abs(x-.25)<1e-6))
  assert.throws(()=>guideDetail(f,{...frame,width:1},f))
})

test('a detail impulse is local, bounded and neutral',()=>{
  const f={...frame,data:new Float32Array(3*n).fill(.25)}
  const data=new Float32Array(3*n)
  data[0]=100
  const g=guideDetail(f,{...frame,data},f)
  assert.equal(g.data[0],1)
  assert.ok(Math.abs(g.data[width-1]-.25)<1e-6)
  assert.ok(g.data.every((v,i)=>v>=0 && v<=1 && v===g.data[i%n]))
})

test('shadow correction preserves flat fields, bright pixels and gamut',()=>{
  const data=new Float32Array(3*n).fill(.002)
  assert.deepEqual(shadowDetail({...frame,data}).data,data)
  const copy=frame.data.slice()
  const out=shadowDetail(frame).data
  assert.deepEqual(frame.data,copy)
  assert.ok(out.every((v,i)=>v>=0&&v<=1&&(copy[i]<.03||copy[i]===v)))
})

test('shadow rounding keeps alpha, alters at most one code and bypasses midtones',()=>{
  const data=Float32Array.from([.002,.25,.002,.25,.002,.25])
  const rgba=Uint8ClampedArray.from([7,7,7,255,137,137,137,255])
  const before=rgba.slice()
  roundShadows({width:2,height:1,data},rgba)
  assert.deepEqual(rgba.slice(3),before.slice(3))
  assert.ok(rgba.reduce((n,v,i)=>n+Math.abs(v-before[i]),0)<=1)
})
