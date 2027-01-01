import type {LinearFrame} from '@/lib/raw/round11Processor'

// Radius is zero at the optical center and one (squared) at each corner.
// The correction vanishes at neutral black and white.
export function calibrate(frame:LinearFrame, dr:number, kind:string, coefficients:number[][]) {
  if(dr!==100 || kind!=='G')return frame
  const {width:w,height:h,data}=frame
  const n=w*h
  if(w<2 || h<2 || data.length!==3*n || coefficients.length!==25 ||
    coefficients.some(row=>row.length!==3 || !row.every(Number.isFinite)))throw Error('Invalid calibration')
  const out=new Float32Array(data.length)
  const f=new Float64Array(25)
  for(let y=0;y<h;y++){
    const dy=(2*y/(h-1)-1)*h
    for(let x=0;x<w;x++){
      const dx=(2*x/(w-1)-1)*w
      const radius=(dx*dx+dy*dy)/(w*w+h*h)
      const i=y*w+x
      const g=.2126*data[i]+.7152*data[i+n]+.0722*data[i+2*n]
      const k=g*(1-g)
      f[6]=k; f[7]=k*radius; f[8]=k*g; f[9]=k*g*radius
      for(let c=0;c<3;c++){
        const v=data[i+c*n], chroma=v-g
        f[c]=v*(1-v); f[c+3]=f[c]*radius
        f[10+c]=chroma; f[13+c]=chroma*g; f[16+c]=chroma*radius
        f[19+c]=chroma*chroma; f[22+c]=chroma*chroma*g
      }
      for(let c=0;c<3;c++){
        let v=data[i+c*n]
        for(let j=0;j<25;j++)v+=f[j]*coefficients[j][c]
        if(!Number.isFinite(v))throw Error('Nonfinite output')
        out[i+c*n]=Math.min(1,Math.max(0,v))
      }
    }
  }
  return {width:w,height:h,data:out}
}

// Fit the source response and spatial falloff together. The existing automatic
// preview supplies extra color information, without dictating the tone curve.
export function response(raw:LinearFrame,auto:LinearFrame,dr:number,kind:string,
                         knots:number[],coefficients:number[][]) {
  if(dr!==100 || kind!=='G')return auto
  const {width:w,height:h,data}=raw
  const n=w*h
  const normalized=coefficients.length===69
  if(w<2 || h<2 || w!==auto.width || h!==auto.height || auto.data.length!==3*n ||
     data.length!==3*n || (!normalized && coefficients.length!==51) || knots.length!==16 ||
     knots.some((v,i)=>!Number.isFinite(v)||(i>0&&v<=knots[i-1])) ||
     coefficients.some(row=>row.length!==3||!row.every(Number.isFinite)))throw Error('Invalid response')
  const out=new Float32Array(3*n)
  const f=new Float64Array(coefficients.length)
  for(let y=0;y<h;y++){
    const dy=(2*y/(h-1)-1)*h
    for(let x=0;x<w;x++){
      const dx=(2*x/(w-1)-1)*w
      const radius=(dx*dx+dy*dy)/(w*w+h*h)
      const i=y*w+x
      const g=.2126*data[i]+.7152*data[i+n]+.0722*data[i+2*n]
      for(let j=0;j<15;j++){
        f[j]=Math.max(0,Math.min(1,(g-knots[j])/(knots[j+1]-knots[j])))
        f[15+j]=radius*f[j]
      }
      for(let c=0;c<3;c++){
        const chroma=data[i+c*n]-g,v=auto.data[i+c*n]
        f[30+c]=chroma; f[33+c]=chroma*g; f[36+c]=chroma*chroma; f[39+c]=chroma*radius
        if(normalized){
          const h=chroma/(g+.02)
          f[51+c]=h; f[54+c]=h*chroma; f[57+c]=h*h
          f[60+c]=h*radius; f[63+c]=h*chroma*radius; f[66+c]=h*h*chroma
        }
        f[42+c]=v; f[45+c]=v*radius; f[48+c]=v*v
      }
      for(let c=0;c<3;c++){
        let v=data[i+c*n]
        for(let j=0;j<f.length;j++)v+=f[j]*coefficients[j][c]
        if(!Number.isFinite(v))throw Error('Nonfinite response')
        out[i+c*n]=Math.min(1,Math.max(0,v))
      }
    }
  }
  return {width:w,height:h,data:out}
}
