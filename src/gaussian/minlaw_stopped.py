"""
Minimum law at the first crossing of an upper level.

Old test: keep paths with pi_end > 0.99, take the min over the whole path, use s(1).
New test: stop every path at its FIRST hit of a level b (0.5 / 0.9 / 0.99), take the min
up to that moment, and use the law of the process stopped at b:
    P(min > m) = (s(x) - s(m)) / (s(b) - s(m)),   s(y) = y^(1-2w) / (1-2w).
No path is thrown away for its final value; paths that never reach b are "censored"
and their share is reported.  Level b < 1 also removes the need for pi to reach 1
(GMM classes overlap, so pi_end can stay below 1).

Unguided paths are conditioned two ways:
  argmax  - on the final label argmax pi_end (an event fixed by the final image);
  latent  - on the latent mixture label Y, by weighting each (path, class) pair with
            pi_end[class] = P(Y = class | path); then h = pi exactly.
usage: python minlaw_stopped.py 1000   |   python minlaw_stopped.py 4000
"""
import sys, json, time
import numpy as np
from scipy import stats

TSTEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
PART = sys.argv[2] if len(sys.argv) > 2 else "ug"
from meander_test import run, s_fun, min_law_u, set_grid

set_grid(TSTEPS)
LEVELS = [0.5, 0.9, 0.99]


def stopped(p, w, b):
    """p: (steps+1, n) path of pi_target incl. final value. Returns u for paths that hit b, mask."""
    x = p[0]
    hit = p >= b
    has = hit.any(0) & (x < b)
    tau = np.argmax(hit, 0)
    cm = np.minimum.accumulate(p, 0)
    M = np.clip(cm[tau, np.arange(p.shape[1])], 1e-30, None)
    u = (s_fun(x, w) - s_fun(M, w)) / (s_fun(b, w) - s_fun(M, w))
    return u, has


def wks(u, wt):
    """KS distance of a weighted sample from Uniform(0,1); p-value with effective n."""
    o = np.argsort(u); u, wt = u[o], wt[o]
    F = np.cumsum(wt) / wt.sum()
    Fm = np.concatenate([[0.0], F[:-1]])
    Dst = float(max((F - u).max(), (u - Fm).max()))
    neff = wt.sum() ** 2 / (wt ** 2).sum()
    return Dst, float(stats.kstwo.sf(Dst, int(round(neff)))), float(neff)


def old_test(PI_t, pend_t, w):
    st = PI_t[0]; mn = PI_t.min(0); ok = pend_t > 0.99
    u = min_law_u(st[ok], np.minimum(mn[ok], st[ok]), w)
    k = stats.kstest(u, "uniform")
    return {"n": int(ok.sum()), "dropped": float(1 - ok.mean()), "D": float(k.statistic), "p": float(k.pvalue)}


def new_test(path, w, weights=None):
    out = {}
    for b in LEVELS:
        u, has = stopped(path, w, b)
        wt = np.ones_like(u) if weights is None else weights
        cens = float(wt[~has].sum() / wt.sum())
        Dst, pv, neff = wks(u[has], wt[has])
        out[f"b={b:g}"] = {"n_eff": round(neff), "censored": cens, "D": Dst, "p": pv}
    return out


res = {"T": TSTEPS}
t0 = time.time()

def unguided_part():
    if TSTEPS == 1000:
        d = np.load("unguided.npz"); PI, pend = d["PI"].astype(np.float64), d["pend"].astype(np.float64)
    else:
        PI, _, pend = run(2000, seed=1); PI, pend = PI.astype(np.float64), pend.astype(np.float64)
    N = PI.shape[1]; ar = np.arange(N); fin = pend.argmax(1)
    full = np.concatenate([PI, pend[None]], 0)                  # (steps+1, N, 10)
    res["unguided_argmax"] = {"old": old_test(PI[:, ar, fin], pend[ar, fin], 1.0),
                              "new": new_test(full[:, ar, fin], 1.0)}
    pp = full.reshape(full.shape[0], -1)                        # latent label: (path, class) pairs
    res["unguided_latent"] = {"new": new_test(pp, 1.0, weights=pend.reshape(-1))}
    res["unguided_pi_end"] = {"share_max_below_0.99": float((pend.max(1) < 0.99).mean()),
                              "share_max_below_0.9": float((pend.max(1) < 0.9).mean())}
    print("unguided done", round(time.time() - t0), "s", flush=True)


def guided_part():
    for w in [1.0, 2.0, 4.0]:          # same seeds as meander_test.py / finer.py
        Ng = 800
        tgt = np.random.default_rng(int(10 * w)).integers(0, 10, Ng)
        PIg, _, pg = run(Ng, w=w, target=tgt, seed=int(100 + w))
        a_ = np.arange(Ng)
        p = PIg[:, a_, tgt].astype(np.float64); e = pg[a_, tgt].astype(np.float64)
        path = np.concatenate([p, e[None]], 0)
        res[f"guided_w{w:g}"] = {"old": old_test(p, e, w), "new": new_test(path, w),
                                 "share_target_end_below_0.99": float((e < 0.99).mean())}
        print("w", w, "done", round(time.time() - t0), "s", flush=True)


if "u" in PART: unguided_part()
if "g" in PART: guided_part()
json.dump(res, open(f"results_minlaw_stopped_T{TSTEPS}_{PART}.json", "w"), indent=1)


def row(name, r):
    o = r.get("old")
    s = f"{name:18s}"
    s += f" old: D={o['D']:.3f} p={o['p']:.3f} drop={100*o['dropped']:.2f}% |" if o else " " * 37 + "|"
    for b in LEVELS:
        x = r["new"][f"b={b:g}"]
        s += f" b={b:g}: D={x['D']:.3f} p={x['p']:.3f} cens={100*x['censored']:.2f}% |"
    return s


print(f"\nT = {TSTEPS}")
for k in ["unguided_argmax", "unguided_latent", "guided_w1", "guided_w2", "guided_w4"]:
    if k in res: print(row(k, res[k]))
print("pi_end:", res.get("unguided_pi_end"), {k: res[k]["share_target_end_below_0.99"] for k in res if k.startswith("guided")})
