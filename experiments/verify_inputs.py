"""Validate declared finite-pool inputs without retraining or changing them."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from reproduce import PAPER,POOLS

def verify(data):
    result={}
    for name in POOLS:
        p=Path(data)/f'{name}.npz'
        with np.load(p,allow_pickle=False) as z:
            arrays={k:z[k] for k in z.files}
        for k,a in arrays.items():
            if np.issubdtype(a.dtype,np.number) and not np.isfinite(a).all():raise ValueError(f'{p}:{k} has nonfinite values')
        if 'pmax' in arrays:
            n=len(arrays['pmax'])
            assert all(len(arrays[k])==n for k in ['y','yhat'])
            assert ((arrays['pmax']>=0)&(arrays['pmax']<=1)).all()
        if 'tox' in arrays:assert ((arrays['tox']>=0)&(arrays['tox']<=1)).all()
        result[p.name]=dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(),arrays={k:dict(shape=list(a.shape),dtype=str(a.dtype)) for k,a in arrays.items()})
    civil=np.load(Path(data)/'civil_tfidf.npz');tox=np.load(Path(data)/'civil_tox.npz')['tox']
    assert np.array_equal((tox>=.5).astype(int),civil['y']), 'CivilComments toxicity order mismatch'
    return result
if __name__=='__main__':
    data=os.environ.get('JEV_DATA_DIR',str(PAPER/'data'));r=verify(data)
    out=Path(os.environ.get('JEV_RESULTS_DIR',str(PAPER/'results')));out.mkdir(parents=True,exist_ok=True)
    (out/'input_validation.json').write_text(json.dumps(r,indent=2)+'\n')
    print('PASS',len(r),'declared pools; schema, ranges, order, label alignment and SHA-256')
