import type {LinearFrame} from '@/lib/raw/round11Processor'

// Only color differences are filtered. Compare adjacent samples in both
// brightness and color to avoid carrying a cast across high-contrast edges.
export function refineColor(base:LinearFrame, color:LinearFrame, dr:number, kind:string){
  if(dr!==100 || kind!=='G')return base
  const {width:w,height:h,data}=base,n=w*h
  if(!n || w!==color.width || h!==color.height || data.length!==3*n ||
     color.data.length!==3*n)throw Error('Invalid color frames')
  const luma=(a:Float32Array,i:number)=>.2126*a[i]+.7152*a[i+n]+.0722*a[i+2*n]
  const light=new Float64Array(n)
  let src=new Float32Array(3*n),dst=new Float32Array(3*n)
  for(let i=0;i<n;i++){
    const y=light[i]=luma(data,i), other=luma(color.data,i)
    const fade=1-y*y
    for(let j=i;j<3*n;j+=n){
      const c=data[j]-y
      src[j]=c+fade*(color.data[j]-other-c)
    }
  }
  const radius=Math.max(1,Math.round(2*Math.max(w,h)/1536))
  for(const stride of [1,w]){
    for(let i=0;i<n;i++){
      const pos=stride===1?i%w:Math.floor(i/w)
      const last=(stride===1?w:h)-1-pos
      let sum=0,red=0,blue=0
      const range=.01+.12*light[i]
      for(let k=-Math.min(pos,radius);k<=Math.min(last,radius);k++){
        const j=i+k*stride
        const dy=(light[j]-light[i])/range
        const dr=(src[j]-src[i])/(2*range)
        const db=(src[j+2*n]-src[i+2*n])/(2*range)
        const weight=(1-Math.abs(k)/(radius+1))/(1+dy*dy+dr*dr+db*db)
        sum+=weight
        red+=weight*src[j]
        blue+=weight*src[j+2*n]
      }
      dst[i]=red/sum
      dst[i+2*n]=blue/sum
    }
    const tmp=src
    src=dst
    dst=tmp
  }
  for(let i=0;i<n;i++){
    const y=light[i],red=src[i],blue=src[2*n+i]
    const green=-(.2126*red+.0722*blue)/.7152
    const gain=Math.min(1-.1*.03/(.03+y), y/Math.max(1e-12,-red,-green,-blue),
                        (1-y)/Math.max(1e-12,red,green,blue))
    dst[i]=y+gain*red
    dst[i+n]=y+gain*green
    dst[i+2*n]=y+gain*blue
    if(!Number.isFinite(dst[i])||Math.abs(luma(dst,i)-y)>1e-7)throw Error('Color drift')
  }
  return {width:w,height:h,data:dst}
}

// Match the shared sampling grid at working resolution. Keep the original
// response near white, where a tiny color difference can clip a channel.
export function sampleColor(base:LinearFrame,color:LinearFrame,offset:number[],dr:number,kind:string){
  if(dr!==100 || kind!=='G')return base
  const {width:w,height:h,data}=base,n=w*h
  if(!n || color.width!==w || color.height!==h || data.length!==3*n ||
     color.data.length!==3*n || offset.length!==2 ||
     offset.some(v=>!Number.isFinite(v)||Math.abs(v)>=1))throw Error('Invalid sampling grid')
  const tmp=new Float32Array(3*n),out=new Float32Array(3*n)
  for(let i=0;i<n;i++){
    const y=.2126*data[i]+.7152*data[i+n]+.0722*data[i+2*n]
    const weight=Math.max(0,Math.min(1,(1-y)/.15))
    for(let j=i;j<3*n;j+=n)tmp[j]=data[j]+weight*(color.data[j]-data[j])
  }
  const [dx,dy]=offset,ax=Math.abs(dx),ay=Math.abs(dy)
  for(let y=0;y<h;y++){
    const yy=Math.min(h-1,Math.max(0,y+Math.sign(dy)))
    for(let x=0;x<w;x++){
      const xx=Math.min(w-1,Math.max(0,x+Math.sign(dx)))
      for(let channel=0;channel<3;channel++){
        const a=channel*n+y*w,b=channel*n+yy*w
        const top=tmp[a+x]*(1-ax)+tmp[a+xx]*ax
        const bottom=tmp[b+x]*(1-ax)+tmp[b+xx]*ax
        out[a+x]=top*(1-ay)+bottom*ay
      }
    }
  }
  return {width:w,height:h,data:out}
}

// Reduce luminance noise on the original grid. Use local variance and
// checkerboard energy to avoid smoothing gradients and coherent features.
export function cleanLight(base:LinearFrame,color:LinearFrame,dr:number,kind:string,detail=false){
  if(dr!==100 || kind!=='G')return base
  const {width:w,height:h,data}=base,n=w*h
  if(!n || color.width!==w || color.height!==h || data.length!==3*n ||
     color.data.length!==3*n)throw Error('Invalid light frames')
  const root=new Float64Array(n),out=new Float32Array(3*n)
  for(let i=0;i<n;i++)root[i]=Math.sqrt(.2126*data[i]+.7152*data[i+n]+.0722*data[i+2*n])
  for(let i=0;i<n;i++){
    const r=root[i],x=i%w,y=r*r
    const left=x?-1:0,right=x<w-1?1:0,up=i>=w?-w:0,down=i<n-w?w:0
    let sum=0,squares=0,mixed=0
    for(let k=-1;k<=1;k++){
      const row=k===0?0:k<0?up:down
      const a=root[i+row+left]-r,b=root[i+row]-r,c=root[i+row+right]-r
      sum+=a+b+c
      squares+=a*a+b*b+c*c
      mixed+=(a-2*b+c)*(k===0?-2:1)
    }
    const average=sum/9
    const variance=Math.max(0,squares/9-average*average)
    // Only reduce detail when the high-frequency residual and the
    // center-minus-neighborhood residual have the same sign.
    const noise=Math.min(1,mixed*mixed/(36*variance+1e-12))
    const fade=Math.min(1,Math.max(0,(.95-y)/.15))
    // Correlated high frequencies in red, green and blue are more
    // likely to be structure. Reduce filtering where they agree.
    let strength=.5
    if(detail && variance>0){
      let energy=0,common=0
      for(let k=i;k<3*n;k+=n){
        const z=4*data[k]-2*(data[k+left]+data[k+right]+data[k+up]+data[k+down])
          +data[k+up+left]+data[k+up+right]+data[k+down+left]+data[k+down+right]
        common+=z
        energy+=z*z
      }
      const agreement=common*common/(3*energy+1e-12)
      strength=1-.8*agreement**4
    }
    const amount=strength*fade*noise/(1+(variance/.000036)**2)
    const delta=Math.sign(average)*Math.min(Math.abs(average),Math.max(0,-Math.sign(average)*mixed/6))
    const next=(r+amount*delta)**2
    const chroma=(j:number)=>data[j]-y+fade*(color.data[j]-data[j])
    const a=chroma(i),b=chroma(i+n),c=chroma(i+2*n)
    const gain=Math.min(1,next/Math.max(1e-12,-a,-b,-c),(1-next)/Math.max(1e-12,a,b,c))
    out[i]=next+gain*a
    out[i+n]=next+gain*b
    out[i+2*n]=next+gain*c
  }
  return {width:w,height:h,data:out}
}
