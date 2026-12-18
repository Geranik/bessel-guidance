"""
Is the T=1000 deviation of the min law just discrete monitoring of the minimum?
Continuity correction (Broadie-Glasserman-Kou): the minimum of a Brownian path seen only
on a grid is higher than the true one by about 0.5826 * sqrt(step variance).
In the intrinsic clock the step variance at step i is q_i, so we lower the observed
minimum by 0.5826 * sqrt(q at the argmin step) and redo the stopped test (b = 0.5).
"""
import sys, json, time
import numpy as np
from scipy import stats

from meander_test import run, s_fun

B1 = 0.5826  # -zeta(1/2)/sqrt(2*pi)


def ks_stopped(p, q, w, b, corr):
    x = p[0]; hit = p >= b; has = hit.any(0) & (x < b); tau = np.argmax(hit, 0)
    n = p.shape[1]; u = np.empty(n)
    for j in np.where(has)[0]:
        seg = p[: tau[j] + 1, j]
        i = int(seg.argmin()); M = seg[i]
        if corr and i < q.shape[0]:
            M = M - B1 * np.sqrt(q[i, j])
        M = max(M, 1e-30)
        u[j] = (s_fun(x[j], w) - s_fun(M, w)) / (s_fun(b, w) - s_fun(M, w))
    k = stats.kstest(u[has], "uniform")
    return float(k.statistic), float(k.pvalue), int(has.sum())


res = {}
d = np.load("unguided.npz")
PI, Q, pend = d["PI"].astype(np.float64), d["Q"].astype(np.float64), d["pend"].astype(np.float64)
ar = np.arange(PI.shape[1]); fin = pend.argmax(1)
p = np.concatenate([PI[:, ar, fin], pend[None, ar, fin]], 0); q = Q[:, ar, fin]
res["unguided"] = {c: ks_stopped(p, q, 1.0, 0.5, c == "corrected") for c in ["raw", "corrected"]}
del PI, Q
print("unguided", res["unguided"], flush=True)
for w in [1.0, 2.0, 4.0]:
    Ng = 800
    tgt = np.random.default_rng(int(10 * w)).integers(0, 10, Ng)
    PIg, Qg, pg = run(Ng, w=w, target=tgt, seed=int(100 + w))
    a = np.arange(Ng)
    p = np.concatenate([PIg[:, a, tgt], pg[None, a, tgt]], 0).astype(np.float64)
    q = Qg[:, a, tgt].astype(np.float64)
    res[f"w{w:g}"] = {c: ks_stopped(p, q, w, 0.5, c == "corrected") for c in ["raw", "corrected"]}
    print(w, res[f"w{w:g}"], flush=True)
json.dump(res, open("results_minlaw_bgk_T1000.json", "w"), indent=1)
