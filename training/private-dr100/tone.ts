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

/** Private DR100: retain the curve when neural exposure differs substantially.
 * One weight for the entire frame avoids seams between regions. */
export function adaptiveTone(raw: LinearFrame, model: LinearFrame, dr: number, kind: string) {
  if (dr !== 100 || kind !== 'G') return { frame: model, weight: 0 }
  const n = raw.width * raw.height
  if (!n || model.width !== raw.width || model.height !== raw.height ||
      raw.data.length !== 3*n || model.data.length !== 3*n) throw Error('Invalid tone inputs')
  const base = anchor(raw, raw, dr, kind)
  const luma = (rgb: Float32Array, i: number) =>
    .2126 * rgb[i] + .7152 * rgb[n+i] + .0722 * rgb[2*n+i]
  let gap = 0
  for (let i=0; i<n; i++) gap += Math.abs(luma(model.data,i) - luma(base.data,i))
  // Measure before clipping. An overexposed prediction may otherwise appear safe.
  const scale = Math.max(...curve.within_session_luma_mae.map(pair => pair[1]))
  if (!Number.isFinite(gap) || !(scale>0 && scale<1)) throw Error('Invalid tone scale')
  const t = Math.min(1, Math.max(0, gap / n / scale - .5))
  const weight = (1 - t*t*(3 - 2*t)) / 3
  if (weight === 0) return {frame: base, weight}
  const src = raw.data
  for (let i=0; i<n; i++) {
    const u = luma(src,i)
    const initial = luma(base.data,i)
    const bounded = Math.min(1, Math.max(0, luma(model.data,i)))
    const goal = initial + weight * (bounded - initial)
    const peak = Math.max(src[i], src[n+i], src[2*n+i])
    const gain = Math.min(goal / Math.max(u,1e-6), (1-goal) / Math.max(peak-u,1e-6))
    for (let j=i; j<3*n; j+=n) base.data[j] = goal + (src[j]-u) * gain
  }
  return {frame: base, weight}
}
