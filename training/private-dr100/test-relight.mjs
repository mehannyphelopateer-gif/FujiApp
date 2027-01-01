import {balanceLight} from './relight.ts'
import test from 'node:test'
import assert from 'node:assert/strict'

function sample(fn){
 const data=new Float32Array(3*81)
 for(let i=0;i<data.length;i++)data[i]=fn(i%9,Math.floor(i/9)%9,Math.floor(i/81))
 return {width:9,height:9,data}
}

test('constant light, saturated boundaries, and non-DR100 controls',()=>{
 for(const value of [0,.18,1]){
  const flat=sample(()=>value)
  assert.deepEqual(balanceLight(flat,100,'G'),flat)
 }
 const edge=sample((x,y,c)=>x<4?Number(c===0):Number(c===1))
 const result=balanceLight(edge,100,'G')
 assert.ok(result.data.every((v,i)=>v>=0&&v<=1&&Math.abs(v-edge.data[i])<1e-7))
 for(const [dr,k] of [[200,'G'],[400,'G'],[100,'W']])assert.equal(balanceLight(edge,dr,k),edge)
 assert.throws(()=>balanceLight({...edge,width:1},100,'G'))
 edge.data[0]=NaN
 assert.throws(()=>balanceLight(edge,100,'G'))
})

test('constant chroma survives a brightness fluctuation',()=>{
 const src=sample((x,y,c)=>.15+c*.05+(x===4&&y===4 ? .005 : 0))
 const before=src.data.slice()
 const {data}=balanceLight(src,100,'G')
 assert.deepEqual(src.data,before)
 assert.ok(data[40]<before[40]&&data[40]>=.15)
 for(let i=0;i<81;i++){
  for(const c of [81,162]){
   assert.ok(Math.abs((data[i+c]-data[i])-(before[i+c]-before[i]))<1e-7)
  }
 }
 assert.ok(data.every(x=>x>=0&&x<=1))
})

test('colored shadow noise falls without changing neutral brightness',()=>{
 const image=sample((x,y,c)=>.02+(x===4&&y===4?[.01,-.01*.2126/.7152,0][c]:0))
 const {data}=balanceLight(image,100,'G')
 assert.ok(data[40]<image.data[40]&&data[40]>.02)
 for(let i=0;i<81;i++){
  const y=.2126*data[i]+.7152*data[i+81]+.0722*data[i+162]
  assert.ok(Math.abs(y-.02)<1e-7)
 }
})
