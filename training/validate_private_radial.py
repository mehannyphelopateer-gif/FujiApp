"""Isolated, paired WebGPU check using the previous private renderer as the baseline."""
import sys
import json
import subprocess
from pathlib import Path
from shutil import copyfile
from validate_private_color import stage, DEST, ROOT, HERE, pairs, decode
import numpy as np
from color_metrics import linear_srgb_to_lab, ciede2000


def prepare(folder,dev,direct=False,perceptual=False,aligned=False,denoise=False,detail=False,relight=False,edges=False,regions=False):
    stage(folder)
    copyfile(HERE/'private-dr100/radial.ts',folder/'radial.ts')
    copyfile(DEST/'radial.json',folder/'radial.json')
    if dev:
        copyfile(DEST/'cases.json',folder/'cases.json')
        for path in (DEST/'fixtures').glob('[0-9]*.bin'):
            link=folder/path.name
            if not link.is_symlink():
                link.symlink_to(path.resolve())
            assert link.resolve()==path.resolve()
    p=folder/'Private.tsx'
    s="""import {calibrate} from './radial'
import coefficients from './radial.json'
"""+p.read_text()
    a=s.index(' const first=')
    b=s.index(' const target=',a)
    s=s[:a]+""" const first=shadowColor(next,lifted,model)
 const preview=calibrate(first,dr,kind,coefficients)
"""+s[b:]
    # Reproduce the previous canvas exactly, including its display rounding.
    s=s.replace(' drawProcessorResult(canvases[2],target)',""" if(lift>0){
   const ctx=canvases[0].getContext('2d')!
   const pixels=ctx.getImageData(0,0,width,height)
   roundLuminance(first,pixels.data)
   ctx.putImageData(pixels,0,0)
 }
 drawProcessorResult(canvases[2],target)""")
    s=s.replace('Previous shadow lift','Previous automatic').replace('Brightness correction','Radial calibration')
    s=s.replace('Automatic shadow color','Radial calibration').replace('Local development photos','Local comparison')
    if direct:
        copyfile(DEST/'response.json',folder/'response.json')
        s=s.replace("import {calibrate}", "import curve from './curve.json'\nimport {response}")
        s=s.replace("from './radial.json'", "from './response.json'")
        s=s.replace('calibrate(first,dr,kind,coefficients)','response(raw,first,dr,kind,curve.x,coefficients)')
    if perceptual:
        assert direct
        copyfile(HERE/'private-dr100/perceptual.ts',folder/'perceptual.ts')
        copyfile(DEST/'perceptual.json',folder/'perceptual.json')
        s="""import {refineColor} from './perceptual'
import normalized from './perceptual.json'
"""+s
        a=s.index(' const first=')
        b=s.index(' const target=',a)
        s=s[:a]+""" const automatic=shadowColor(next,lifted,model)
 const first=response(raw,automatic,dr,kind,curve.x,coefficients)
 const color=response(raw,automatic,dr,kind,curve.x,normalized)
 const preview=refineColor(first,color,dr,kind)
"""+s[b:]
        s=s.replace('raw,model,next,first,output','raw,model,automatic,first,output')
        if not denoise:
            s=s.replace('if(__COLOR__ && value>0)',"if(dr===100 && kind==='G')")
        s=s.replace('   return canvas',"""   if(f===automatic && lift>0){
     const ctx=canvas.getContext('2d')!
     const pixels=ctx.getImageData(0,0,width,height)
     roundLuminance(f,pixels.data)
     ctx.putImageData(pixels,0,0)
   }
   return canvas""")
        s=s.replace('Previous automatic','Prior calibration').replace('Radial calibration','Perceptual color')
    if aligned:
        assert perceptual
        copyfile(DEST/'offset.json',folder/'offset.json')
        s=s.replace('import {refineColor}',"import offset from './offset.json'\nimport {sampleColor,refineColor}")
        s=s.replace('const preview=refineColor(first,color,dr,kind)',
                    'const preview=sampleColor(first,refineColor(first,color,dr,kind),offset,dr,kind)')
    if denoise:
        assert perceptual and not aligned
        s=s.replace('import {refineColor}', 'import {cleanLight,refineColor}')
        s=s.replace('const preview=refineColor(first,color,dr,kind)',
                    'const preview=cleanLight(first,refineColor(first,color,dr,kind),dr,kind)')
    if detail:
        assert denoise
        copyfile(HERE/'private-dr100/detail.ts',folder/'detail.ts')
        s="import {guideColor} from './detail'\n"+s
        s=s.replace('const first=response(', 'const base=response(')
        s=s.replace('const preview=cleanLight(first,refineColor(first,color,dr,kind),dr,kind)',"""const smooth=refineColor(base,color,dr,kind)
 const first=cleanLight(base,smooth,dr,kind)
 const preview=cleanLight(base,guideColor(base,color,smooth,dr,kind),dr,kind,true)""")
        s=s.replace('Perceptual color','Guided color').replace('Prior calibration','Perceptual color')
        assert 'const preview=cleanLight(base,guideColor(' in s
    if relight:
        assert detail
        copyfile(HERE/'private-dr100/relight.ts',folder/'relight.ts')
        s="import {balanceLight} from './relight'\n"+s
        s=s.replace('const first=cleanLight(base,smooth','const earlier=cleanLight(base,smooth')
        s=s.replace('const preview=cleanLight(base,guideColor','const first=cleanLight(base,guideColor')
        s=s.replace(" const target=await read('target')"," const preview=balanceLight(first,dr,kind)\n const target=await read('target')")
        s=s.replace('raw,model,automatic,first,output','raw,model,earlier,first,output')
        s=s.replace('f===automatic && lift>0','f===earlier && lift>0')
        s=s.replace('Guided color','Balanced light').replace('Perceptual color','Guided color')
        assert 'const preview=balanceLight(' in s and 'raw,model,earlier,first,output' in s
    if edges:
        assert relight
        from private_dr100_edges import native_sizes
        (folder/'native.json').write_text(json.dumps(native_sizes(dev)))
        s="import native from './native.json'\n"+s
        copyfile(HERE/'private-dr100/edges.ts',folder/'edges.ts')
        s="import {refineEdges} from './edges'\n"+s
        s=s.replace(' const earlier=cleanLight(base,smooth,dr,kind)\n','')
        s=s.replace('const first=cleanLight(base,guideColor','const earlier=cleanLight(base,guideColor')
        s=s.replace('const preview=balanceLight(first,dr,kind)','const first=balanceLight(earlier,dr,kind)\n const preview=refineEdges(first,dr,kind,native[i])')
        s=s.replace('Balanced light','Edge correction').replace('Guided color','Balanced light')
        assert 'const preview=refineEdges(' in s and s.count('const earlier=')==1
    if regions:
        assert edges
        from private_dr100_geometry import estimate
        (folder/'geometry.json').write_text(json.dumps(estimate(folder,dev),allow_nan=False))
        copyfile(HERE/'private-dr100/geometry.ts',folder/'geometry.ts')
        s="import geometry from './geometry.json'\nimport {sampleGeometry,guideDetail,shadowDetail,roundShadows} from './geometry'\n"+s
        s=s.replace('const earlier=cleanLight','const guided=cleanLight')
        s=s.replace('const first=balanceLight(earlier','const earlier=balanceLight(guided')
        s=s.replace('const preview=refineEdges(first,dr,kind,native[i])',
                    'const first=refineEdges(earlier,dr,kind,native[i])\n const mapped=sampleGeometry(earlier,first,geometry[i])\n const preview=mapped===first?first:shadowDetail(guideDetail(mapped,await read("guide"),first))')
        # Only the new output uses the shadow quantizer.
        s=s.replace('if(__COLOR__ && value>0){','if(__COLOR__ && (value>0 || mapped!==first)){')
        s=s.replace('roundLuminance(output,image.data)','if(mapped===first)roundLuminance(output,image.data)\n   else roundShadows(output,image.data)')
        assert 'else roundShadows(' in s
        validation=folder/'validation.mjs'
        validation.write_text(validation.read_text().replace('input|target','input|guide|target'))
        s=s.replace('Edge correction','Preview detail').replace('Balanced light','Edge correction')
        assert s.index('const preview=mapped')<s.index("const target=await read('target')")
    p.write_text(s)
    subprocess.run(['node',folder/'build.mjs','--color'],cwd=ROOT,check=True)
    subprocess.run(['node','validation.mjs','--radial']+(['--denoise'] if denoise else [])+(['--aligned'] if aligned else [])+(['--perceptual'] if perceptual else [])+(['--development'] if dev else []),cwd=folder,check=True)


def png_scores(folder,i):
    ref=decode(folder/f'{i}-5.png')
    lab=linear_srgb_to_lab(ref)
    scores=[]
    for j in (1,3,4):
        x=decode(folder/f'{i}-{j}.png')
        diff=x-ref
        scores.append([abs(diff @ np.array([.2126,.7152,.0722])).mean(),
                       abs(diff).mean(),ciede2000(linear_srgb_to_lab(x),lab).mean()])
    return scores


def comparison(scores):
    assert np.isfinite(scores).all()
    out={}
    for k,name in enumerate(('luminance','rgb','delta_e_00')[:scores.shape[2]]):
        neural,previous,current=scores[:,:,k].T
        def versus(b):
            d=current-b
            return dict(better=int((d < -1e-8).sum()),worse=int((d > 1e-8).sum()),
                        tied=int((abs(d)<=1e-8).sum()),worst_loss=float(max(0,d.max())))
        out[name]=dict(neural=float(neural.mean()),previous=float(previous.mean()),current=float(current.mean()),
                       vs_previous=versus(previous),vs_neural=versus(neural),
                       vs_better_of_both=versus(np.minimum(neural,previous)))
    return out


def report(folder,dev,png):
    rows=json.loads((folder/'scores.json').read_text())
    n=12 if dev else 20
    assert [row['i'] for row in rows]==list(range(15 if dev else 20))
    assert len(png)==n
    if dev:
        for i in range(15):
            assert (folder/f'{i}-3.png').read_bytes()==(DEST/f'color/{i}-1.png').read_bytes()
            if i>=n:
                assert (folder/f'{i}-3.png').read_bytes()==(folder/f'{i}-4.png').read_bytes()
    values=np.array([row['scores'] for row in rows[:n]])
    if not dev:
        previous=json.loads((HERE/'diagnostics/private-dr100-retrospective.json').read_text())
        for j,key in [(1,'neural'),(3,'final')]:
            for c,metric in enumerate(['luminance','rgb']):
                assert abs(values[:,j,c].mean()-previous['linear'][key]['mean'][metric])<1e-8
    return dict(count=n,unchanged_controls=3 if dev else 0,
                worse_than_as_shot_rgb=int((values[:,4,1]>values[:,0,1]).sum()),
                linear=comparison(values[:,[1,3,4]]),decoded_png=comparison(np.array(png)))


if __name__=='__main__':
    import tempfile
    dev=sys.argv[1]=='development'
    if not dev and sys.argv[1]!='retrospective':
        raise ValueError('Specify development or retrospective')
    from contextlib import nullcontext
    direct='--response' in sys.argv
    workspace=nullcontext(DEST.parent/('response-dev' if direct else 'radial-dev')) if dev else tempfile.TemporaryDirectory(dir=DEST.parent)
    with workspace as tmp:
        folder=Path(tmp).resolve()
        folder.mkdir(exist_ok=True)
        if not dev:
            pairs(folder)
        prepare(folder,dev,direct)
        results=report(folder,dev,[png_scores(folder,i) for i in range(12 if dev else 20)])
        print(json.dumps(results,indent=2,allow_nan=False))
        if direct:
            for domain in ('linear','decoded_png'):
                for metric in ('luminance','rgb'):
                    if results[domain][metric]['vs_better_of_both']['worse']:
                        raise SystemExit(f'Regression in {domain} {metric}')
            if results['worse_than_as_shot_rgb']:
                raise SystemExit('Regression against as-shot RGB')
