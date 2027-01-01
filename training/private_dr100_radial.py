"""Fit a smooth radial and color residual from the nine DR100 training pairs."""
import json
import numpy as np
from private_dr100_tone import DEST, BINDING, HERE, ROOT, checked, luminance
from private_dr100_adaptive import adjust, session, SEEDS

def features(rgb):
    h,w,_=rgb.shape
    xx,yy=np.meshgrid(np.linspace(-1,1,w),np.linspace(-1,1,h))
    radius=((xx*w)**2+(yy*h)**2)[...,None]/(w*w+h*h)
    g=luminance(rgb)[...,None]
    a=rgb*(1-rgb)
    k=g*(1-g)
    c=rgb-g
    return np.concatenate([a,a*radius,k,k*radius,k*g,k*radius*g,c,c*g,c*radius,c*c,c*c*g],axis=-1)


def solve(x,t,ridge=1e-5):
    # Iteratively reweighted ridge regression downweights misregistered edges.
    weight=np.ones(len(t))
    for _ in range(5):
        a=x.T*weight
        b=np.linalg.solve(a@x+np.eye(x.shape[1])*ridge*len(x),a@t)
        weight=.01/np.sqrt(.005**2+((x@b-t)**2).mean(1))
    return b


def fit(perceptual=False):
    rows=json.loads(checked(HERE/'diagnostics/dr100-support-study-pair-readiness.json',BINDING).read_text())['rows']
    curve=json.loads(checked(DEST/'curve.json','8a3d9c3441a6358065bdd7a9b23914d986e65f2d1dca5550e67c20c3231fe14d').read_text())
    assert len(rows)==9
    models=[session(s,'neutral') for s in SEEDS]
    inputs,targets,direct,residual=[],[],[],[]
    for row in rows:
        x,y=[np.load(checked(ROOT/row[k]['file'],row[k]['sha256']),allow_pickle=False) for k in ('input','target')]
        feeds=dict(linear_rgb=x.transpose(2,0,1)[None],capture_dr_condition=np.zeros((1,1),dtype=np.float32))
        p=(sum(m.run(['corrected_linear_rgb'],feeds)[0][0] for m in models)/3).transpose(1,2,0)
        z,weight=adjust(x[::12,::12],p[::12,::12],curve)
        # In these nine frames the existing automatic lift is inactive.
        assert luminance(z).mean()>=.18 or luminance(p[::12,::12]).mean()<=luminance(z).mean() or weight==0
        raw=x[::12,::12].astype(float)
        direct.append(direct_features(raw,z.astype(float),perceptual).reshape(-1,69 if perceptual else 51))
        residual.append((y[::12,::12].astype(float)-raw).reshape(-1,3))
        inputs.append(features(z.astype(float)).reshape(-1,25))
        targets.append((y[::12,::12].astype(float)-z).reshape(-1,3))
    if perceptual:
        b=solve(np.concatenate(direct),np.concatenate(residual),1e-6)
        (DEST/'perceptual.json').write_text(json.dumps(b.tolist(),allow_nan=False))
        return
    b=solve(np.concatenate(inputs),np.concatenate(targets))
    (DEST/'radial.json').write_text(json.dumps(b.tolist(),allow_nan=False))

    coefficients=solve(np.concatenate(direct),np.concatenate(residual),1e-6)
    (DEST/'response.json').write_text(json.dumps(coefficients.tolist(),allow_nan=False))


def direct_features(source,auto,perceptual=False):
    # Piecewise linear source response plus a radial coefficient at each knot.
    from private_dr100_tone import KNOTS
    h,w,_=source.shape
    xx,yy=np.meshgrid(np.linspace(-1,1,w),np.linspace(-1,1,h))
    radius=((xx*w)**2+(yy*h)**2)[...,None]/(w*w+h*h)
    g=luminance(source)[...,None]
    c=source-g
    f=np.clip((g-KNOTS[:-1])/np.diff(KNOTS),0,1)
    terms=[f,f*radius,c,c*g,c*c,c*radius,auto,auto*radius,auto*auto]
    if perceptual:
        # Soft denominator limits the influence of noise close to black.
        h=c/(g+.02)
        terms.extend([h,h*c,h*h,h*radius,h*c*radius,h*h*c])
    return np.concatenate(terms,axis=-1)


if __name__=='__main__':
    import sys
    fit('--perceptual' in sys.argv)
