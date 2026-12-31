"""Score the frozen curve and neutral ensemble independently of browser display."""
import json
import numpy as np
from diagnose_private_ensemble import session, SEEDS, linear_srgb_to_lab, ciede2000
from private_dr100_tone import DEST, luminance, recolor


def measure(z,y,lab):
    dy = luminance(z)-luminance(y)
    hi = lab[...,0]>=75
    return dict(l1=float(abs(z-y).mean(dtype=np.float64)),bias=float(dy.mean()),
                luma=float(abs(dy).mean()),highlight=float((abs(dy)*hi).mean()),
                color=float(ciede2000(linear_srgb_to_lab(z),lab).mean()))


def run():
    cases = json.loads((DEST/'cases.json').read_text())
    curve = json.loads((DEST/'curve.json').read_text())
    models = [session(s,'neutral') for s in SEEDS]
    results = []
    for case in cases:
        i,dr=case['i'],case['dr']
        def load(k):
            return np.fromfile(DEST/f'fixtures/{i}-{k}.bin',dtype='<f4').reshape(3,case['height'],case['width'])
        x=load('input')
        feeds=dict(linear_rgb=x[None],capture_dr_condition=np.array([[np.log2(dr/100)/2]],dtype=np.float32))
        pred=(sum(m.run(['corrected_linear_rgb'],feeds)[0][0] for m in models)/3).transpose(1,2,0)
        raw=x.transpose(1,2,0)
        if dr==100 and case['kind']=='G':
            result=recolor(raw,pred,curve)
            plain=recolor(raw,raw,curve)
        else:
            result=pred
        y=load('target').transpose(1,2,0)
        lab=linear_srgb_to_lab(y)
        stats=dict(i=i,dr=dr,old=measure(pred,y,lab),new=measure(result,y,lab))
        if 'expected' in case and abs(stats['old']['l1']-case['expected'])>1e-6:
            raise ValueError('Prior prediction mismatch')
        if dr==100:
            stats.update(raw=measure(raw,y,lab),plain=measure(plain,y,lab))
        results.append(stats)
        (DEST/'native.json').write_text(json.dumps(results,indent=2,allow_nan=False))
        print(i, *(round(stats[k]['l1'],5) for k in ('raw','old','new') if k in stats),flush=True)


if __name__=='__main__':
    run()
