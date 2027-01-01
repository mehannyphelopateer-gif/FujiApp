"""Estimate the camera sampling offset on the nine training pairs only."""
import cv2
import json
import numpy as np
from private_dr100_tone import DEST, HERE, ROOT, BINDING, checked, luminance


def registration(image,reference):
    def light(x):
        return (np.sqrt(luminance(x).clip(0,1))*255).astype('uint8')
    a,b=light(image),light(reference)
    points=cv2.goodFeaturesToTrack(b,1000,.003,15)
    matches,good,_=cv2.calcOpticalFlowPyrLK(b,a,points,None,winSize=(21,21),maxLevel=2)
    delta=(matches-points)[:,0]
    mask=(good[:,0]>0)&(np.linalg.norm(delta,axis=1)<12)
    if mask.sum()<50:
        raise ValueError('Insufficient corner matches')
    return np.median(delta[mask],axis=0)


if __name__=='__main__':
    cv2.setNumThreads(1)
    rows=json.loads(checked(HERE/'diagnostics/dr100-support-study-pair-readiness.json',BINDING).read_text())['rows']
    assert len(rows)==9
    offsets=[]
    for row in rows:
        x,y=[np.load(checked(ROOT/row[k]['file'],row[k]['sha256']),allow_pickle=False) for k in ('input','target')]
        offsets.append(registration(x,y))
    (DEST/'offset.json').write_text(json.dumps(np.median(offsets,axis=0).tolist(),allow_nan=False))
