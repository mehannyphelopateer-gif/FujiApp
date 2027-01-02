import test from 'node:test'
import assert from 'node:assert/strict'
import {refineEdges} from './edges.ts'

function frame(width=160,height=240){
 const data=new Float32Array(width*height*3)
 return {width,height,data}
}

test('other modes and unknown sensor windows pass through',()=>{
 const f=frame()
 for(const [dr,k] of [[200,'G'],[400,'G'],[100,'P']])
  assert.equal(refineEdges(f,dr,k,[5178,7752]),f)
 assert.equal(refineEdges(f,100,'G',[1000,2000]),f)
 assert.equal(refineEdges(f,100,'G',[]),f)
 assert.throws(()=>refineEdges(f,100,'G',[7752,5178]))
 assert.throws(()=>refineEdges({...f,data:new Float32Array(3)},100,'G',[5149,7728]))
})

test('uniform fields remain uniform and a saturated step cannot ring or wrap',()=>{
 for(const size of [[5178,7752],[5149,7728],[7752,5178],[7728,5149]]){
  const f=size[0]<size[1]?frame():frame(240,160)
  const n=f.width*f.height
  f.data.fill(.18,0,n)
  for(let i=0;i<n;i++)f.data[i+n]=Number(i%f.width>=f.width/2)
  const v=f.data.slice()
  const out=refineEdges(f,100,'G',size)
  assert.deepEqual(v,f.data)
  assert.deepEqual(out.data.slice(0,n),v.slice(0,n))
  assert.ok(out.data.every(x=>x>=0&&x<=1))
  for(let i=0;i<n;i+=f.width){
   assert.equal(out.data[i+n],0)
   assert.equal(out.data[i+n+f.width-1],1)
  }
 }
})

test('half-pixel interpolation stays between neighbors on a linear ramp',()=>{
 const f=frame(1026,1536)
 const n=f.width*f.height
 for(let i=0;i<n;i++)f.data[i]=(i%f.width)/f.width
 const out=refineEdges(f,100,'G',[5178,7752])
 const x=448
 const q=x+.65*((x-512.5)*(5152/5178-1)+2.25*1026/5178)
 assert.ok(Math.abs(q-x-.5)<.01)
 assert.ok(Math.abs(out.data[x]*1026-q)<.06)
})
