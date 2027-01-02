import type {LinearFrame} from '@/lib/raw/round11Processor'

// A bounded polynomial maps output coordinates directly to balanced RGB.
// This step uses coordinates only. The detail guide is applied separately.
export function sampleGeometry(frame:LinearFrame, fallback:LinearFrame, c:number[]){
  if(frame===fallback || c.length!==6 || !c.every(Number.isFinite))return fallback
  const {width:w,height:h,data}=frame,n=w*h,scale=Math.max(w,h)/2
  const [tx,ty,sx,sy,k1,k2]=c
  const radius2=1+(Math.min(w,h)/Math.max(w,h))**2
  const slope=Math.max(Math.abs(sx),Math.abs(sy))+3*Math.abs(k1)*radius2+5*Math.abs(k2)*radius2**2
  if(Math.hypot(tx,ty)>2 || slope>scale*.1)return fallback
  const out=new Float32Array(3*n)
  const weights=new Float64Array(8)
  function cubic(t:number,i:number){
    const u=1-t,a=-.5
    weights[i]=a*t*u*u
    weights[i+1]=1+(a+2)*t*t*t-(a+3)*t*t
    weights[i+2]=1+(a+2)*u*u*u-(a+3)*u*u
    weights[i+3]=a*u*t*t
  }
  for(let j=0;j<h;j++){
    const y=(j-(h-1)/2)/scale
    for(let i=0;i<w;i++){
      const x=(i-(w-1)/2)/scale,r=x*x+y*y,k=r*(k1+k2*r)
      const dx=tx+x*(sx+k),dy=ty+y*(sy+k)
      if(dx*dx+dy*dy>144)return fallback
      const u=Math.min(w-1,Math.max(0,i+dx)),v=Math.min(h-1,Math.max(0,j+dy))
      const l=Math.floor(u),t=Math.floor(v),right=Math.min(l+1,w-1)
      cubic(u-l,0)
      cubic(v-t,4)
      for(let z=0;z<3*n;z+=n){
        let sum=0
        for(let b=0;b<4;b++){
          const row=z+Math.min(h-1,Math.max(0,t+b-1))*w
          sum+=weights[b+4]*(weights[0]*data[row+Math.max(0,l-1)]+weights[1]*data[row+l]+
            weights[2]*data[row+right]+weights[3]*data[row+Math.min(w-1,l+2)])
        }
        const top=z+t*w,bottom=z+Math.min(t+1,h-1)*w
        const a=data[top+l],b=data[top+right],d=data[bottom+l],e=data[bottom+right]
        out[z+j*w+i]=Math.max(Math.min(a,b,d,e),Math.min(sum,Math.max(a,b,d,e)))
      }
    }
  }
  return {width:w,height:h,data:out}
}

// Three normalized box passes approximate a Gaussian with sigma 4.
// Replicate borders so differences near an edge cannot wrap around.
function lowPass(input:Float32Array,w:number,h:number){
  const tmp=new Float32Array(input.length),out=new Float32Array(input.length)
  function pass(src:Float32Array,dst:Float32Array,length:number,lines:number,step:number,stride:number,r:number){
    for(let j=0;j<lines;j++){
      const start=j*stride
      let sum=(r+1)*src[start]
      for(let k=1;k<=r;k++)sum+=src[start+Math.min(k,length-1)*step]
      for(let i=0;i<length;i++){
        dst[start+i*step]=sum/(2*r+1)
        sum+=src[start+Math.min(i+r+1,length-1)*step]-src[start+Math.max(0,i-r)*step]
      }
    }
  }
  for(const r of [3,3,4]){
    pass(input,tmp,w,h,1,w,r)
    pass(tmp,out,h,w,w,1,r)
    input=out
  }
  return out
}

export function guideDetail(frame:LinearFrame,guide:LinearFrame,prior:LinearFrame){
  const {width:w,height:h,data}=frame,n=w*h
  if(prior.width!==w||prior.height!==h||guide.width!==w||guide.height!==h||guide.data.length!==3*n)throw Error('Invalid guide')
  const light=new Float32Array(n),delta=new Float32Array(n)
  const red=new Float32Array(n),blue=new Float32Array(n)
  for(let i=0;i<n;i++){
    const y=.2126*data[i]+.7152*data[i+n]+.0722*data[i+2*n]
    light[i]=y>(6/29)**3?116*Math.cbrt(y)-16:y*(29/3)**3
    const detail=guide.data[i+n],quiet=guide.data[i+2*n]
    // Approximate perceptual chroma via the derivative of the Lab lightness
    // curve. Keep the linear toe finite, including at complete black.
    const scale=Math.max(24,light[i]+16)**2
    red[i]=(data[i]-y)/scale
    blue[i]=(data[i+2*n]-y)/scale
    const shadow=1/(1+(light[i]/12)**2)
    const boost=(.035+.075*shadow)*detail
    delta[i]=(guide.data[i]-light[i])*(1-.4*quiet)+Math.max(-.25,Math.min(.25,boost))
  }
  const mean=lowPass(delta,w,h),out=new Float32Array(3*n)
  for(let i=0;i<n;i++){
    // Fuse near-agreeing estimates, retaining the new position across
    // strong boundaries. The contribution is bounded by 0.2 L*.
    const estimate=light[i]+delta[i]-mean[i]
    const old=.2126*prior.data[i]+.7152*prior.data[i+n]+.0722*prior.data[i+2*n]
    const diff=(old>(6/29)**3?116*Math.cbrt(old)-16:old*(29/3)**3)-estimate
    const l=Math.min(100,Math.max(0,estimate+.5*diff/(1+(diff/.8)**2)))
    const next=l>8?((l+16)/116)**3:l*(3/29)**3
    // A small binomial filter suppresses color noise without filtering L*.
    const x=i%w,left=x?-1:0,right=x<w-1?1:0
    const top=i<w?i:i-w,bottom=i>=n-w?i:i+w
    const scale=Math.max(24,l+16)**2
    function chroma(v:Float32Array){
      const row=(j:number)=>v[j+left]+2*v[j]+v[j+right]
      return scale*(.5*v[i]+(row(top)+2*row(i)+row(bottom))/32)
    }
    const r=chroma(red),b=chroma(blue),g=-(.2126*r+.0722*b)/.7152
    const gain=Math.min(1,next/Math.max(1e-12,-r,-g,-b),(1-next)/Math.max(1e-12,r,g,b))
    out[i]=next+gain*r
    out[i+n]=next+gain*g
    out[i+2*n]=next+gain*b
  }
  return {width:w,height:h,data:out}
}

// Reduce single-pixel noise near black and restore contrast at a wider
// scale. Both kernels reflect at the boundary without repeating the edge.
function gaussian(src:Float32Array,w:number,h:number,sigma:number){
  const radius=Math.round(4*sigma)
  const weights=Array.from({length:2*radius+1},(_,i)=>Math.exp(-.5*((i-radius)/sigma)**2))
  const sum=weights.reduce((a,b)=>a+b)
  function axis(length:number){
    const idx=new Int32Array(length*weights.length)
    for(let i=0;i<length;i++)for(let k=0;k<weights.length;k++){
      const j=Math.abs(i+k-radius)
      idx[i*weights.length+k]=j>=length?2*(length-1)-j:j
    }
    return idx
  }
  const xs=axis(w),ys=axis(h),tmp=new Float32Array(w*h),out=new Float32Array(w*h)
  for(let j=0;j<h;j++)for(let i=0;i<w;i++){
    let x=0
    for(let k=0;k<weights.length;k++)x+=weights[k]*src[j*w+xs[i*weights.length+k]]
    tmp[j*w+i]=x/sum
  }
  for(let j=0;j<h;j++)for(let i=0;i<w;i++){
    let x=0
    for(let k=0;k<weights.length;k++)x+=weights[k]*tmp[ys[j*weights.length+k]*w+i]
    out[j*w+i]=x/sum
  }
  return out
}

export function shadowDetail(frame:LinearFrame){
  const {width:w,height:h,data}=frame,n=w*h
  if(w<9||h<9)return frame
  const light=new Float32Array(n)
  for(let i=0;i<n;i++){
    const y=.2126*data[i]+.7152*data[i+n]+.0722*data[i+2*n]
    light[i]=y>(6/29)**3?116*Math.cbrt(y)-16:y*(29/3)**3
  }
  const fine=gaussian(light,w,h,.65),wide=gaussian(light,w,h,2)
  const out=data.slice()
  for(let i=0;i<n;i++){
    const l=light[i]
    if(l>=16)continue
    const fade=(1-(l/16)**2)**2
    const shift=fade*.5*(fine[i]-l+.2*(l-wide[i]))*(3/29)**3
    for(let j=i;j<3*n;j+=n)out[j]=Math.min(1,Math.max(0,data[j]+shift))
  }
  return {width:w,height:h,data:out}
}

const codeLight=Float64Array.from({length:256},(_,code)=>{
  const x=code/255
  return x<=.04045?x/12.92:((x+.055)/1.055)**2.4
})
const luma=[.2126,.7152,.0722]

// Within the linear toe of CIE lightness, one code step can alter weak
// gradients. Balance luminance accuracy with squared channel error.
export function roundShadows(frame:LinearFrame,pixels:Uint8ClampedArray){
  const {width,height,data}=frame,n=width*height
  if(pixels.length!==4*n||data.length!==3*n)throw Error('Invalid display dimensions')
  for(let i=0;i<n;i++){
    const y=.2126*data[i]+.7152*data[i+n]+.0722*data[i+2*n]
    if(y>(6/29)**3)continue
    let residual=0
    for(let c=0;c<3;c++)residual+=luma[c]*(data[i+c*n]-codeLight[pixels[i*4+c]])
    let best=0,index=-1,value=0
    for(let c=0;c<3;c++){
      const k=i*4+c,current=pixels[k]
      const error=data[i+c*n]-codeLight[current]
      const other=current+Math.sign(error)
      if(other<0||other>255)continue
      const delta=codeLight[other]-codeLight[current]
      const gain=residual**2-(residual-luma[c]*delta)**2
      const cost=(delta-error)**2-error**2
      const score=gain-.5*cost
      if(score>best){best=score;index=k;value=other}
    }
    if(index>=0)pixels[index]=value
  }
}
