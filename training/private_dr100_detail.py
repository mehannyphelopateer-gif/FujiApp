"""Reference-relative measurements on the private renderer's saved PNGs."""
from pathlib import Path
import json
import cv2
import numpy as np

cv2.setNumThreads(1)


def read(path):
    rgb=cv2.imread(str(path),cv2.IMREAD_COLOR)
    if rgb is None:
        raise ValueError('Missing preview')
    return cv2.cvtColor(rgb.astype('float32')/255,cv2.COLOR_BGR2Lab)


def grad(y):
    return np.stack([cv2.Sobel(y,-1,*axis,ksize=3,scale=.125) for axis in [(1,0),(0,1)]])


def measure_detail(folder,i,slots=(3,4)):
    ref=read(folder/f'{i}-5.png')
    y=ref[:,:,0]
    g=grad(y)
    energy=(g*g).sum(0)
    strong=energy>=max(1,np.percentile(energy,90))
    texture=(energy>.25)&~strong
    flat=energy<.0625
    def high(a,s):
        return a-cv2.GaussianBlur(a,(0,0),s)
    def score(j):
        x=read(folder/f'{i}-{j}.png')
        assert x.shape==ref.shape
        d=x-ref
        diff=grad(d[:,:,0])
        result={}
        for k,mask in [('edge',strong),('texture',texture),('flat',flat)]:
            if not mask.any():
                raise ValueError('Insufficient spatial support')
            result[k+'_gradient_error']=np.sqrt((diff*diff).sum(0))[mask].mean(dtype=float)
            if k!='flat':
                result[k+'_projection']=1+(g*diff).sum(0)[mask].sum(dtype=float)/energy[mask].sum(dtype=float)
        for s in (1,2):
            h=high(d,s)
            result[f'light_{s}']=np.abs(h[:,:,0]).mean(dtype=float)
            result[f'color_{s}']=np.abs(h[:,:,1:]).mean(dtype=float)
        return result
    return [score(j) for j in slots]


def summarize(rows):
    out={}
    for name in rows[0][0]:
        a,b=np.array([[r[name] for r in row] for row in rows]).T
        assert np.isfinite([a,b]).all()
        delta=b-a
        out[name]=dict(before=a.mean(),after=b.mean(),lower=int((delta<-1e-8).sum()),
                       higher=int((delta>1e-8).sum()),minimum=delta.min(),maximum=delta.max())
    return out


def local_detail(folder,i,slots=(3,4)):
    # Local displacement is estimated with the old lightness only. Reuse
    # that one integer match for every version, with no interpolation.
    ref=read(folder/f'{i}-5.png')
    frames=[read(folder/f'{i}-{j}.png') for j in slots]
    def bands(a):
        return a-cv2.GaussianBlur(a,(0,0),1.25)
    target=bands(ref)
    inputs=list(map(bands,frames))
    h,w=target.shape[:2]
    step=48
    stats=[]
    for y in range(4,h-step-4,step):
        for x in range(4,w-step-4,step):
            block=target[y:y+step,x:x+step]
            if block[:,:,0].std()<1:
                continue
            score=cv2.matchTemplate(inputs[0][y-4:y+step+4,x-4:x+step+4,0],block[:,:,0],cv2.TM_CCORR_NORMED)
            _,peak,_,(dx,dy)=cv2.minMaxLoc(score)
            if peak<.8 or dx in (0,8) or dy in (0,8):
                continue
            a,b=y+dy-4,x+dx-4
            stats.append([block]+[z[a:a+step,b:b+step] for z in inputs])
    if not stats:
        raise ValueError('No matched structure')
    t,*frames=np.asarray(stats,dtype=float).transpose(1,0,2,3,4)
    def measure(x):
        out={}
        for name,c in [('light',slice(0,1)),('color',slice(1,3))]:
            signal=t[...,c]
            forecast=x[...,c]
            out[name+'_local_error']=abs(forecast-signal).mean()
            out[name+'_local_projection']=(forecast*signal).sum()/(signal**2).sum()
        return out
    return [measure(x) for x in frames],len(stats)


def report_detail(folder,rows,dev,guided):
    from validate_private_perceptual import report,compare
    n=12 if dev else 20
    group='development' if dev else 'retrospective'
    scores=json.loads((folder/'scores.json').read_text())
    assert len(scores)==(15 if dev else 20) and len(rows)==n
    png=np.asarray([r['png'] for r in rows])
    if not guided:
        accuracy=report(folder,dev,png)
        original=Path(__file__).parent/f'diagnostics/private-dr100-denoise-{group}.json'
        assert accuracy==json.loads(original.read_text())
    else:
        if dev:
            for i in range(15):
                for j,slot in [(3,4),(5,5)]:
                    assert (folder/f'{i}-{j}.png').read_bytes()==(folder.parent/'denoise-dev'/f'{i}-{slot}.png').read_bytes()
                if i>=n:
                    assert (folder/f'{i}-3.png').read_bytes()==(folder/f'{i}-4.png').read_bytes()
            (folder/'display-color.json').write_text(json.dumps(png[:,:,2].tolist()))
        base=json.loads((Path(__file__).parent/f'diagnostics/private-dr100-denoise-{group}.json').read_text())
        accuracy={}
        for domain,values in [('linear',np.asarray([r['scores'] for r in scores[:n]])[:,2:]),('decoded_png',png)]:
            accuracy[domain]={}
            for key,v in compare(values).items():
                assert abs(v['response']-base[domain][key]['perceptual'])<1e-8
                accuracy[domain][key]=dict(previous=v['response'],guided=v['perceptual'],**v['vs_response'])
    support=[r['count'] for r in rows if r['count']]
    return dict(count=n,matched_images=len(support),matched_blocks=sum(support),
                whole=summarize([r['full'] for r in rows]),
                matched=summarize([r['matched'] for r in rows if r['count']]),
                accuracy=accuracy)


def collect(folder,dev,guided):
    from validate_private_perceptual import measure
    rows=[]
    for i in range(12 if dev else 20):
        b,n=local_detail(folder,i)
        rows.append(dict(full=measure_detail(folder,i),matched=b,count=n,png=measure(folder,i)))
    return report_detail(folder,rows,dev,guided)


if __name__=='__main__':
    import argparse
    from contextlib import nullcontext
    import tempfile
    from validate_private_radial import prepare,pairs,DEST
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group',choices=['development','retrospective'])
    parser.add_argument('--baseline',action='store_true')
    args=parser.parse_args()
    dev=args.group=='development'
    guided=not args.baseline
    name='guided' if guided else 'denoise'
    workspace=nullcontext(DEST.parent/(name+'-dev')) if dev else tempfile.TemporaryDirectory(dir=DEST.parent)
    with workspace as tmp:
        folder=Path(tmp).resolve()
        folder.mkdir(exist_ok=True)
        if not dev:
            pairs(folder)
        prepare(folder,dev,direct=True,perceptual=True,denoise=True,detail=guided)
        result=collect(folder,dev,guided)
        print(json.dumps(result,indent=2,allow_nan=False))
        if guided:
            if any(m['worse'] for metrics in result['accuracy'].values() for m in metrics.values()):
                raise SystemExit('A color or brightness regression remains')
            for key in ('light_1','light_2','color_1','color_2','flat_gradient_error','texture_gradient_error'):
                if result['whole'][key]['higher']:
                    raise SystemExit(f'Detail check failed for {key}')
