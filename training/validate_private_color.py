"""Fixed retrospective private app check. No photo-level exports or model selection."""
import json
import subprocess
import tempfile
from pathlib import Path
from shutil import copyfile

import numpy as np
from PIL import Image
from color_metrics import linear_srgb_to_lab, ciede2000
from diagnose_private_ensemble import HERE, ROOT, MODELS, GRAPHS, PARENT, checked
from private_dr100_tone import DEST, BINDING
import run_dr100_independent_validation as prior

FROZEN = '4949a2acfa8b8c2a98f48cb27f8e533af3566194'
CURVE = '8a3d9c3441a6358065bdd7a9b23914d986e65f2d1dca5550e67c20c3231fe14d'
STAGES = ['identity', 'neural', 'adaptive', 'shadow', 'final']


def stage(folder):
    def frozen(path):
        return subprocess.check_output(['git','show',FROZEN+':'+path], cwd=ROOT)
    for name in ('tone.ts','exposure.ts','Private.tsx','build.mjs'):
        (folder/name).write_bytes(frozen('training/private-dr100/'+name))
    copyfile(checked(DEST/'curve.json', CURVE),folder/'curve.json')
    template = frozen('src/lib/raw/round11Processor.ts').decode()
    for seed,digest in enumerate(GRAPHS['neutral'],42):
        graph = MODELS/f'final-heldout-runtime-parity/seed{seed}-neutral/treated.onnx'
        copyfile(checked(graph,digest),folder/f'm{seed}.onnx')
        code = template.replace('../../../training/exports/round11/round11-seed42.onnx',f'./m{seed}.onnx')
        code = code.replace('5f155bbf83a1e112756a3c4a96554a9f87053de58dd68bb54d32e6d6f0fd264d',digest)
        assert digest in code and f'./m{seed}.onnx' in code
        (folder/f'm{seed}.ts').write_text(code)
    # Instrument only scoring after all rendering decisions, including display rounding.
    app = folder/'Private.tsx'
    marker = ' panel.current!.dataset.stats=JSON.stringify(result)'
    source = app.read_text()
    assert source.count(marker)==1
    app.write_text(source.replace(marker, """
 const stages=[raw,model,next,first,output]
 const scores=stages.map(f=>[luma(f),loss(f)])
 const extra=stages.slice(0,3).map(f=>{
   const canvas=document.createElement('canvas')
   drawProcessorResult(canvas,f)
   return canvas
 })
 Object.assign(window,{validationCanvases:[...extra,...canvases]})
 panel.current!.dataset.stats=JSON.stringify({...result,scores})"""))
    copyfile(HERE/'private-dr100/validation.mjs',folder/'validation.mjs')


def pairs(folder):
    _,_,q=prior.metadata()
    receipt=prior.S.read_committed(prior.INPUT_PROOF)
    assert receipt['verified'] and receipt['local_manifest_sha256']==prior.S.sha(prior.P.QUALIFIED)
    proof=json.loads(checked(prior.PRIVATE_INPUT_PROOF,receipt['local_input_proof_sha256']).read_text())
    by_id={r['case_id']:r for r in proof['rows']}
    history=json.loads(checked(HERE/'diagnostics/neutral-wb-study-manifest.json',PARENT).read_text())
    fit=json.loads(checked(HERE/'diagnostics/dr100-support-study-pair-readiness.json',BINDING).read_text())
    excluded={r['inputs']['G']['source_raf_sha256'] for r in history['scenes']}
    excluded.update(r['source_sha256'] for r in fit['rows'])
    cases={r['raf_sha256'] for r in q['rows']}
    assert len(excluded)==580 and len(cases)==len(by_id)==20 and not cases.intersection(excluded)
    assert {r['case_id'] for r in q['rows']}==set(by_id)
    rows=[]
    for i,row in enumerate(q['rows']):
        x,_,y=prior.tensors(row,q,by_id)
        for label,tensor in [('input',x),('target',y)]:
            tensor.numpy().astype('<f4').tofile(folder/f'{i}-{label}.bin')
        rows.append(dict(i=i,width=x.shape[3],height=x.shape[2],dr=100,kind='G'))
        print('Verified pair',i+1,flush=True)
    (folder/'cases.json').write_text(json.dumps(rows))


def decode(file):
    with Image.open(file) as image:
        assert image.mode in ('RGB','RGBA')
        rgb=np.asarray(image.convert('RGB'),dtype=np.float64)/255
    return np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)


def display_scores(folder,i):
    ref=decode(folder/f'{i}-5.png')
    lab=linear_srgb_to_lab(ref)
    scores=[]
    for j in range(5):
        x=decode(folder/f'{i}-{j}.png')
        assert x.shape==ref.shape
        delta=x-ref
        scores.append([abs(delta @ np.array([.2126,.7152,.0722])).mean(),
                       abs(delta).mean(),ciede2000(linear_srgb_to_lab(x),lab).mean()])
    return scores


def summarize(values,active):
    names=['luminance','rgb','delta_e_00'][:values.shape[2]]
    def table(row):
        return {name:round(float(v),9) for name,v in zip(names,row)}
    def paired(d):
        return {name:dict(better=int((v < -1e-8).sum()),worse=int((v > 1e-8).sum()),
                          tied=int((abs(v)<=1e-8).sum()),max_loss=round(float(max(0,v.max())),9),
                          mean_change=round(float(v.mean()),9))
                for name,v in zip(names,d.T)}
    out={}
    for j,key in enumerate(STAGES):
        x=values[:,j,:]
        out[key]=dict(mean=table(x.mean(0)),median=table(np.median(x,axis=0)))
        if key!='final':
            diff=values[:,4,:]-x
            out[key]['final_minus_stage']=paired(diff)
            out[key]['both_better']=int((diff[:,:2]<-1e-8).all(1).sum())
            if active.any():
                out[key]['active_final_minus_stage']=paired(diff[active])
    if active.any():
        out['active_shadow_minus_adaptive']=paired(values[active,3,:]-values[active,2,:])
    return out


def aggregate(folder,png):
    rows=json.loads((folder/'scores.json').read_text())
    assert [r['i'] for r in rows]==list(range(20))
    active=np.array([r['stops']>0 for r in rows])
    scores=np.array([r['scores'] for r in rows])
    display=np.asarray(png)
    assert scores.shape==(20,5,2) and display.shape==(20,5,3)
    assert np.isfinite(scores).all() and np.isfinite(display).all()
    assert np.array_equal(display[~active,2],display[~active,4])
    assert np.max(abs(scores[:,3,0]-scores[:,4,0]))<1e-8
    return dict(frozen_commit=FROZEN,curve_sha256=CURVE,scenes=len(rows),
                adaptive_blend=sum(r['weight']>0 for r in rows),positive_meter=int(active.sum()),
                color_changed=int((scores[:,3,1]!=scores[:,4,1]).sum()),
                linear=summarize(scores,active),decoded_png=summarize(display,active))


def run():
    with tempfile.TemporaryDirectory(dir=DEST.parent) as tmp:
        folder=Path(tmp).resolve()
        stage(folder)
        pairs(folder)
        subprocess.run(['node',folder/'build.mjs','--color'],cwd=ROOT,check=True)
        subprocess.run(['node','validation.mjs'],cwd=folder,check=True)
        result=aggregate(folder,[display_scores(folder,i) for i in range(20)])
        print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    run()
