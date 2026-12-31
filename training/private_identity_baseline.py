"""As-shot identity reference for private development comparisons."""
import json
import numpy as np
from diagnose_private_ensemble import OUT, development, pair


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    result = {}
    for i,r in enumerate(development()):
        x,y = pair(r,'G')
        result[r['name']] = float(np.mean(np.abs(x-y),dtype=np.float64))
        if i%10==0:
            print(i+1,flush=True)
    (OUT/'baseline.json').write_text(json.dumps(result,allow_nan=False))


if __name__=='__main__':
    run()
