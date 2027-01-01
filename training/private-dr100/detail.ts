import type {LinearFrame} from '@/lib/raw/round11Processor'

// Restore color transitions supported by nearby lightness transitions.
// A local linear fit averages uncorrelated color noise on both sides.
export function guideColor(base:LinearFrame, source:LinearFrame, smooth:LinearFrame, dr:number, kind:string){
  if(dr!==100 || kind!=='G')return smooth
  const {width:w,height:h,data}=base,n=w*h
  if(!n || [base,source,smooth].some(f=>f.width!==w||f.height!==h||f.data.length!==3*n))
    throw Error('Invalid detail frames')
  const y=new Float64Array(n),red=new Float64Array(n),blue=new Float64Array(n)
  const luma=(a:Float32Array,i:number)=>.2126*a[i]+.7152*a[i+n]+.0722*a[i+2*n]
  for(let i=0;i<n;i++){
    const v=y[i]=luma(data,i),other=luma(source.data,i)
    red[i]=(source.data[i]-other)*(1-v*v)+(data[i]-v)*v*v
    blue[i]=(source.data[i+2*n]-other)*(1-v*v)+(data[i+2*n]-v)*v*v
  }
  const out=new Float32Array(3*n)
  for(let i=0;i<n;i++){
    const x=i%w,row=Math.floor(i/w),v=y[i]
    const scale=.006+.055*v
    let sum=0,m=0,r=0,b=0,yy=0,yr=0,yb=0
    for(let dy=Math.max(-2,-row);dy<=Math.min(2,h-1-row);dy++){
      for(let dx=Math.max(-2,-x);dx<=Math.min(2,w-1-x);dx++){
        const j=i+dx+w*dy,t=y[j]-v
        const weight=1/(1+(t/(3*scale))**2)
        sum+=weight
        m+=weight*t
        r+=weight*red[j]
        b+=weight*blue[j]
        yy+=weight*t*t
        yr+=weight*t*red[j]
        yb+=weight*t*blue[j]
      }
    }
    const variance=Math.max(0,yy-m*m/sum)
    const coef=m/(variance+sum*scale*scale*.07)
    const gain=1-.1*.03/(.03+v)
    // Suppress shadow speckle more strongly than bright texture.
    const mix=.6/(1+(v/.22)**2)
    const a=(1-mix)*(smooth.data[i]-v)+mix*gain*(r-coef*(yr-m*r/sum))/sum
    const c=(1-mix)*(smooth.data[i+2*n]-v)+mix*gain*(b-coef*(yb-m*b/sum))/sum
    const g=-(.2126*a+.0722*c)/.7152
    const limit=Math.min(1,v/Math.max(1e-12,-a,-g,-c),(1-v)/Math.max(1e-12,a,g,c))
    out[i]=v+limit*a
    out[i+n]=v+limit*g
    out[i+2*n]=v+limit*c
  }
  return {width:w,height:h,data:out}
}
