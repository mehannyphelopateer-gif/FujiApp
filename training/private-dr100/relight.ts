import type {LinearFrame} from '@/lib/raw/round11Processor'

// Contrast in square-root light makes the gate less sensitive to exposure.
// Limit the adjustment to low-contrast neighborhoods.
export function balanceLight(frame:LinearFrame,dr:number,kind:string){
  if(dr!==100||kind!=='G')return frame
  const {width:w,height:h,data}=frame,n=w*h
  if(!Number.isInteger(w)||!Number.isInteger(h)||w<1||h<1||data.length!==3*n)
    throw Error('Invalid light frame')
  const root=new Float64Array(n)
  const out=new Float32Array(3*n)
  for(let i=0;i<n;i++){
    const y=.2126*data[i]+.7152*data[i+n]+.0722*data[i+2*n]
    if(!Number.isFinite(y)||y<0||y>1)throw Error('Invalid luminance')
    root[i]=Math.sqrt(y)
  }
  for(let i=0;i<n;i++){
    const x=i%w,l=x?-1:0,r=x<w-1?1:0,u=i>=w?-w:0,d=i<n-w?w:0
    const v=root[i],y=v*v
    let mean=0,power=0,red=0,blue=0,light=0
    for(let k=-1;k<=1;k++){
      const j=i+(k<0?u:k>0?d:0),weight=k===0 ? .125 : .0625
      const a=root[j+l]-v,b=root[j]-v,c=root[j+r]-v
      red+=weight*(data[j+l]+2*data[j]+data[j+r])
      blue+=weight*(data[j+2*n+l]+2*data[j+2*n]+data[j+2*n+r])
      light+=weight*(root[j+l]**2+2*root[j]**2+root[j+r]**2)
      mean+=weight*(a+2*b+c)
      power+=weight*(a*a+2*b*b+c*c)
    }
    const variance=Math.max(0,power-mean*mean)
    // Only reduce noise strongly in low-contrast shadows. Use a smaller
    // adjustment for chroma and reconstruct green at the new luminance.
    const confidence=1/((1+(variance/.000036)**2)*(1+(y/.08)**2))
    const next=Math.min(1,Math.max(0,y+.9*v*mean*confidence))
    const dr0=data[i]-y,db0=data[i+2*n]-y
    const cr=dr0+.25*confidence*(red-light-dr0)
    const cb=db0+.25*confidence*(blue-light-db0)
    const cg=-(.2126*cr+.0722*cb)/.7152
    const gain=Math.min(1,next/Math.max(1e-12,-cr,-cg,-cb),
                        (1-next)/Math.max(1e-12,cr,cg,cb))
    out[i]=next+gain*cr
    out[i+n]=next+gain*cg
    out[i+2*n]=next+gain*cb
  }
  return {width:w,height:h,data:out}
}
