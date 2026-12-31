import {useState,useRef} from 'react'
import {drawProcessorResult,renderRound11Frame as a} from './m42'
import {renderRound11Frame as b} from './m43'
import {renderRound11Frame as c} from './m44'
import {anchor} from './tone'
import cases from './cases.json'
declare const __SOURCE_COLOR__: boolean
const labels=['Neutral average','Brightness correction','Fuji reference']
export default function Private(){
 const [index,select]=useState(-1),[busy,setBusy]=useState(false),[status,set]=useState('Choose a development photo.')
 const panel=useRef<HTMLDivElement>(null)
 const [zoom,show]=useState(-1)
 async function run(i:number){
 if(busy)return
 select(i);show(-1);setBusy(true);set('Rendering three models on this Mac…')
 try{
 const {width,height,dr,kind}=cases[i]
 async function read(name:string){
 const r=await fetch('/fixtures/'+i+'-'+name+'.bin')
 if(!r.ok)throw Error('Missing local input')
 const data=new Float32Array(await r.arrayBuffer())
 if(data.length!==width*height*3||!data.every(Number.isFinite))throw Error('Invalid frame')
 return {width,height,data}
 }
 const raw=await read('input')
 const backends=[]
 const data=new Float32Array(raw.data.length)
 for(const render of [a,b,c]){
   const frame=await render(raw,dr)
   backends.push(frame.backend)
   for(let j=0;j<data.length;j++)data[j]+=frame.data[j]
 }
 for(let j=0;j<data.length;j++)data[j]/=3
 const old={width,height,data}
 const next=dr===100 && kind==='G' ? anchor(raw,__SOURCE_COLOR__?raw:old,dr,kind) : old
 const target=await read('target')
 const canvases=panel.current!.querySelectorAll('canvas')
 ;[old,next,target].forEach((f,j)=>drawProcessorResult(canvases[j],f))
 function loss(frame:typeof raw){let d=0;for(let j=0;j<target.data.length;j++)d+=Math.abs(frame.data[j]-target.data[j]);return d/target.data.length}
 const result={i,old:loss(old),current:loss(next),identity:loss(raw),backend:backends.join("/"),unchanged:next===old}
 panel.current!.dataset.stats=JSON.stringify(result)
 set('DR'+dr+' · '+width+' × '+height+' · '+result.backend.toUpperCase()+' · Linear error   '+result.old.toFixed(5)+' → '+result.current.toFixed(5)+'  (lower is better)')
 }catch(e){set('Failed: '+String(e))}finally{setBusy(false)}
 }
 return <main style={{height:'100%',overflow:'auto',padding:'16px 22px',color:'#eee'}}>
 <h1 style={{fontSize:22,fontWeight:700}}>Provia <span style={{color:'#dcb772'}}> / Private comparison</span></h1>
 <p style={{color:'#aaa',fontSize:13,margin:'4px 0 15px'}}>X100VI · Local development photos · {__SOURCE_COLOR__?'RAW colors':'Model colors'} · DR100 correction · Select a frame, then click any view to enlarge.</p>
 <div style={{display:'flex',flexWrap:'wrap',gap:6}}>{cases.map(({i,dr,kind})=><button key={i} disabled={busy} onClick={()=>run(i)} style={{borderRadius:6,background:index===i?'#ebc177':'#282828',color:index===i?'#151515':'white',padding:'8px 12px',fontSize:13}}>{i+1} · DR{dr} {kind==='W'?'Auto':kind==='P'?'6600K':''}</button>)}</div>
 <p role="status" style={{margin:'12px 0',fontSize:13}}>{status}</p>
 <div ref={panel} style={{display:busy||index<0||status.startsWith('Failed')?'none':'grid',gridTemplateColumns:zoom===-1?'repeat(3,minmax(0,1fr))':'1fr',gap:12}}>
 {labels.map((s,j)=><button key={s} onClick={()=>show(zoom===-1?j:-1)} style={{display:zoom===-1||zoom===j?'block':'none',cursor:zoom===-1?'zoom-in':'zoom-out',color:j===1?'#ebc177':'white'}}>{s}<canvas aria-label={s} style={{margin:'8px auto',width:'100%',maxHeight:'60vh',objectFit:'contain'}}/></button>)}
 </div></main>
}
