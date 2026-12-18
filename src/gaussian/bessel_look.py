"""Record the posterior and clock increments for 400 paths per setting."""
import numpy as np
from meander_test import run

res={}
for w in [0.0,1.0,2.0,4.0]:
    N=400
    tgt=np.random.default_rng(int(10*w)+7).integers(0,10,N)
    PI,Q,pend=run(N,w=w,target=tgt if w else None,seed=int(300+w))
    ar=np.arange(N)
    if w==0: tgt=pend.argmax(1)          # unguided: follow the class it ends in
    p=PI[:,ar,tgt].astype(np.float64); q=Q[:,ar,tgt].astype(np.float64)
    res[w]=(p,q)
    print('done',w,flush=True)
np.savez_compressed('bessel_look.npz',**{f'p{w:g}':res[w][0] for w in res},**{f'q{w:g}':res[w][1] for w in res})
