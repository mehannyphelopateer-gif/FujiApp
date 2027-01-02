import type {LinearFrame} from '@/lib/raw/round11Processor'

// Separable cubic interpolation. Retain signed intermediate values until
// both axes are sampled. Clamp each final channel to the enclosing cell.
function axis(length:number,native:number,active:number,offset:number){
  const ids=new Int32Array(length*4),weights=new Float64Array(length*4)
  const a=-.75
  for(let i=0;i<length;i++){
    const q=i+.65*((i-(length-1)/2)*(active/native-1)+offset*length/native)
    const left=Math.floor(q),t=q-left,u=1-t
    for(let k=0;k<4;k++)ids[4*i+k]=Math.max(0,Math.min(length-1,left+k-1))
    weights[4*i]=a*t*u*u
    weights[4*i+1]=1+(a+2)*t*t*t-(a+3)*t*t
    weights[4*i+2]=1+(a+2)*u*u*u-(a+3)*u*u
    weights[4*i+3]=a*u*t*t
  }
  return {ids,weights}
}

export function refineEdges(frame:LinearFrame,dr:number,kind:string,native:number[]){
  if(dr!==100||kind!=='G')return frame
  const [nw,nh]=native,portrait=nh>nw
  const short=Math.min(nw,nh),long=Math.max(nw,nh)
  // X100VI decoder windows only. The active image measures 7728 by 5152.
  if(!((long===7752&&short===5178)||(long===7728&&short===5149)))return frame
  const {width:w,height:h,data}=frame,n=w*h
  if(!Number.isInteger(w)||!Number.isInteger(h)||w<2||h<2||data.length!==3*n||
    (h>w)!==portrait)throw Error('Invalid edge geometry')
  const origin=short===5178?6:24
  const shortOffset=2597.25-(origin+short/2)
  const x=axis(w,nw,portrait?5152:7728,portrait?shortOffset:.5)
  const y=axis(h,nh,portrait?7728:5152,portrait?.5:shortOffset)
  const tmp=new Float32Array(n),out=new Float32Array(n*3)
  for(let c=0;c<3;c++){
    for(let j=0;j<h;j++){
      const row=c*n+j*w
      for(let i=0;i<w;i++){
        let s=0
        for(let k=4*i;k<4*i+4;k++)s+=x.weights[k]*data[row+x.ids[k]]
        tmp[j*w+i]=s
      }
    }
    for(let j=0;j<h;j++){
      const top=c*n+y.ids[j*4+1]*w,bottom=c*n+y.ids[j*4+2]*w
      for(let i=0;i<w;i++){
        let s=0
        for(let k=4*j;k<4*j+4;k++)s+=y.weights[k]*tmp[y.ids[k]*w+i]
        const l=x.ids[i*4+1],r=x.ids[i*4+2]
        const a=data[top+l],b=data[top+r],d=data[bottom+l],e=data[bottom+r]
        out[c*n+j*w+i]=Math.max(Math.min(a,b,d,e),Math.min(s,Math.max(a,b,d,e)))
      }
    }
  }
  return {width:w,height:h,data:out}
}
