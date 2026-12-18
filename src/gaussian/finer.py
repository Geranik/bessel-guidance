"""Compute the full-path minimum diagnostic on the 4,000-step grid."""
import json
import numpy as np
from scipy import stats
from meander_test import run, set_grid, min_law_u

set_grid(4000)
res={}
for w in [2.0, 4.0]:
    Ng=800
    tgt=np.random.default_rng(int(10*w)).integers(0,10,Ng)
    PIg,Qg,pendg=run(Ng,w=w,target=tgt,seed=int(100+w))
    ar=np.arange(Ng); p=PIg[:,ar,tgt].astype(np.float64); qq=Qg[:,ar,tgt].astype(np.float64)
    dp=p[1:]-p[:-1]; m_=(p[:-1]>1e-4)&(p[:-1]<0.999)
    kappa=dp[m_].sum()/(qq[:-1][m_]/p[:-1][m_]).sum()
    st=p[0]; mn=p.min(0); en=pendg[ar,tgt]; ok=en>0.99
    u=min_law_u(st[ok],np.minimum(mn[ok],st[ok]),w); ks=stats.kstest(u,'uniform')
    res[f'w{w:g}']={'kappa':float(kappa),'KS':[float(ks.statistic),float(ks.pvalue)],'n':int(ok.sum())}
    np.save(f'u_fine_w{w:g}.npy',u)
    print(w,res[f'w{w:g}'],flush=True)
json.dump(res,open('results_finer.json','w'),indent=1)
