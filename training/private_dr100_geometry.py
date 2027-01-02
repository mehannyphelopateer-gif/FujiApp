"""Extract the private lightness guide and registration from the RAF and decoded source."""
import hashlib
import json
import struct

import cv2
import numpy as np
from diagnose_private_ensemble import ROOT, checked, development
from validate_private_color import prior


def sources(dev):
    if not dev:
        for row in prior.metadata()[2]['rows']:
            yield checked(ROOT/row['path'],row['raf_sha256'])
        return
    rows=[r for r in development() if r['captureDynamicRange']==100 and r['neutral_kind']=='G']
    for r in rows:
        digest=r['inputs']['G']['source_raf_sha256']
        for p in (ROOT/'calibration-input').rglob(r['name']):
            if hashlib.sha256(p.read_bytes()).hexdigest()==digest:
                yield p
                break
        else:
            raise ValueError('Missing verified development source')


def preview(path,w,h):
    with path.open('rb') as f:
        header=f.read(92)
        if len(header)!=92 or not header.startswith(b'FUJIFILMCCD-RAW'):
            raise ValueError('Invalid RAF header')
        offset,length=struct.unpack('>II',header[84:92])
        if offset<92 or not length or offset+length>path.stat().st_size:
            return None
        f.seek(offset)
        buf=f.read(length)
    if len(buf)!=length:
        raise ValueError('Incomplete embedded preview')
    im=cv2.imdecode(np.frombuffer(buf,np.uint8),cv2.IMREAD_COLOR)
    if im is None or sorted(im.shape[:2])!=[2944,4416]:
        return None
    if abs(im.shape[1]/im.shape[0]-w/h)>.01:
        return None
    from target_tiff import _srgb_gamma_to_linear
    return cv2.resize(_srgb_gamma_to_linear(im.astype('f')/255),(w,h),interpolation=cv2.INTER_AREA)


def guide_features(bgr):
    # Only lightness and luminance-derived features enter the renderer.
    y=.0722*bgr[:,:,0]+.7152*bgr[:,:,1]+.2126*bgr[:,:,2]
    light=116*np.where(y>(6/29)**3,np.cbrt(y),y*(29/6)**2/3+4/29)-16
    # Shared short-axis crop calibration, approximately one native pixel.
    axis=int(light.shape[0]>light.shape[1])
    n=light.shape[axis]
    x=(np.arange(n,dtype='f')-(n-1)/2)/5152
    if axis==0:
        x=x[:,None]
    light=light-x*np.gradient(light,axis=axis)
    def blur(x,s):
        return cv2.GaussianBlur(x,(0,0),s)
    high=light-blur(light,1.75)
    weight=1/(1+blur(high**2,1.3)/1.5)
    return np.stack([light,high,weight]).astype('<f4')


def geometry(source,guide):
    h,w=guide.shape
    def high(x):
        y=x.astype('f')
        return np.clip(128+2*(y-cv2.GaussianBlur(y,(0,0),3)),0,255).astype('uint8')
    a,b=high(source),high(guide)
    p=cv2.goodFeaturesToTrack(b,2200,.004,12)
    if p is None or len(p)<60:
        return []
    def flow(a,b,p):
        q,g,_=cv2.calcOpticalFlowPyrLK(a,b,p,None,winSize=(21,21),maxLevel=2)
        return q,g[:,0]>0
    q,g=flow(b,a,p)
    back,k=flow(a,b,q)
    d=(q-p)[:,0]
    m=g&k&(np.linalg.norm(d,axis=1)<12)&(np.linalg.norm((back-p)[:,0],axis=1)<.25)
    x=(p[m,0]-[(w-1)/2,(h-1)/2])/(max(h,w)/2)
    if len(x)<50 or min(x.std(0))<.07:
        return []
    r=(x*x).sum(1,keepdims=True)
    # Separate axis scales account for rounding of the short frame dimension.
    trans=np.tile(np.eye(2),(len(x),1))
    v=x.reshape(-1,1)
    A=np.hstack((trans,trans*v,(x*r).reshape(-1,1),(x*r*r).reshape(-1,1)))
    y=d[m].flatten()
    weights=np.ones_like(y)
    for _ in range(10):
        # Constrain extrapolation when features cluster near the center.
        B=A*weights[:,None]
        c=np.linalg.solve(B.T@B+np.diag([0,0,.001,.001,.15,.3]),B.T@(y*weights))
        err=A@c-y
        weights=1/np.sqrt(1+(err/.1)**2)
    if not np.isfinite(c).all() or np.median(abs(err))>.25 or max(abs(c))>10:
        return []
    return c.tolist()


def estimate(folder,dev):
    cases=json.loads((folder/'cases.json').read_text())
    out=[]
    for i,path in enumerate(sources(dev)):
        w,h=cases[i]['width'],cases[i]['height']
        a=np.fromfile(folder/f'{i}-input.bin',dtype='<f4').reshape(3,h,w)
        src=255*np.sqrt((.2126*a[0]+.7152*a[1]+.0722*a[2]).clip(0,1))
        guide=preview(path,w,h)
        if guide is None:
            out.append([])
            continue
        features=guide_features(guide)
        c=geometry(src,features[0]*2.55)
        if c:
            features.tofile(folder/f'{i}-guide.bin')
        out.append(c)
    assert len(out)==(12 if dev else 20)
    return out+([[],[],[]] if dev else [])
