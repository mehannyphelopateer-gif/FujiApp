import curve from './curve.json'
import type {LinearFrame} from '@/lib/raw/round11Processor'

export function anchor(raw:LinearFrame, pred:LinearFrame, dr:number, kind:string):LinearFrame {
  if(dr!==100 || kind!=='G')return pred
  const {width,height}=raw,n=width*height,src=raw.data,p=pred.data
  if(width!==pred.width || height!==pred.height || p.length!==3*n || src.length!==p.length)throw Error('Mismatched frames')
  const data=new Float32Array(p.length)
  const {x,y}=curve
  for(let i=0;i<n;i++){
    const u=0.2126*src[i]+0.7152*src[i+n]+0.0722*src[i+2*n]
    let j=1
    while(j<x.length-1 && u>x[j])j++
    const goal=y[j-1]+(y[j]-y[j-1])*(u-x[j-1])/(x[j]-x[j-1])
    const r=Math.max(0,p[i]),g=Math.max(0,p[i+n]),b=Math.max(0,p[i+2*n])
    const light=.2126*r+.7152*g+.0722*b
    const scale=Math.min(goal/Math.max(light,1e-6),(1-goal)/Math.max(Math.max(r,g,b)-light,1e-6))
    data[i]=goal+(r-light)*scale
    data[i+n]=goal+(g-light)*scale
    data[i+2*n]=goal+(b-light)*scale
  }
  if(!data.every(Number.isFinite))throw Error('Invalid adjusted frame')
  return {width,height,data}
}
