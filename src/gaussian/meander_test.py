"""
Feasibility test: class posterior along reverse diffusion trajectories.

Model: exact-score diffusion. MNIST in [-1,1] (as in Lab 3), projected on the top-d PCA
components; each digit class = mixture of K Gaussians (k-means + covariances).
For a Gaussian mixture the noised marginals are Gaussian mixtures again, so the score
grad log p_t(x) and the class posterior pi_c(x,t) = p_t(c | x) are exact.
Sampler: DDPM ancestral step with the Lab 3 linear beta schedule (1e-4 .. 0.02, T=1000).

Predictions (continuous-time theory, checked here in discrete time):
  P1  unguided: pi_c(x_t,t) is a martingale along the reverse chain;
      its increments have variance q = beta_t * |grad pi_c|^2 (intrinsic clock).
  P2  conditioned on the final class c: drift of pi_c = q / pi_c   -> BES(3) in clock q
      (Doob h-transform with h = pi_c); for other classes drift = -q/(1-pi_c).
  P3  classifier guidance with weight w towards class c: drift of pi_c = w * q / pi_c
      -> Bessel process of dimension delta = 2w + 1 in clock q.
  P4  clock-free law of the minimum of pi_c over the path, from the scale function
      s(y) = y^(1-2w)/(1-2w):  P(min > m) = (s(x)-s(m)) / (s(1)-s(m)),  x = start value.
      (w = 1 is also the law for unguided paths conditioned to end in c.)
"""
import gzip, json, os, sys, time
from pathlib import Path
import numpy as np
from scipy import stats
from sklearn.cluster import KMeans

rng = np.random.default_rng(0)
D, K, T = 40, 4, 1000
RAW = Path(os.environ.get("MNIST_RAW", Path(__file__).resolve().parents[2] / "data/MNIST/raw"))

# ---------- data + model ----------
with gzip.open(RAW / "train-images-idx3-ubyte.gz") as f:
    X = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 784).astype(np.float64)
with gzip.open(RAW / "train-labels-idx1-ubyte.gz") as f:
    Y = np.frombuffer(f.read(), np.uint8, offset=8).astype(int)
X = X / 255.0 * 2 - 1                      # [-1,1] like Lab 3
mu0 = X.mean(0)
_, S, Vt = np.linalg.svd(X - mu0, full_matrices=False)
Z = (X - mu0) @ Vt[:D].T                   # PCA scores, n x D
print("PCA var explained", (S[:D] ** 2).sum() / (S ** 2).sum())

means, Us, lams, logw, cls = [], [], [], [], []
for c in range(10):
    Zc = Z[Y == c]
    km = KMeans(K, n_init=4, random_state=0).fit(Zc)
    for k in range(K):
        Zk = Zc[km.labels_ == k]
        C = np.cov(Zk.T) + 1e-2 * np.eye(D)
        lam, U = np.linalg.eigh(C)
        means.append(Zk.mean(0)); Us.append(U); lams.append(lam)
        logw.append(np.log(len(Zk) / len(Z))); cls.append(c)
means, Us, lams = np.array(means), np.array(Us), np.array(lams)
logw, cls = np.array(logw), np.array(cls)
M = len(cls)
Ucat = np.concatenate(list(Us), axis=1)    # D x (M*D)
UcatT = Ucat.T.copy()                      # (M*D) x D
muU = np.einsum("md,mde->me", means, Us)   # M x D : mu_m projected on own basis

def set_grid(steps):
    """Use the original 1,000-step schedule or repeat each quarter-sized beta four times."""
    global T, betas, alphas, abar
    if steps not in (1000, 4000):
        raise ValueError("Choose 1000 or 4000 steps")
    T = steps
    betas = np.linspace(1e-4, 0.02, 1000)
    if T == 4000:
        betas = np.repeat(betas / 4, 4)
    alphas = 1 - betas
    abar = np.cumprod(alphas)


set_grid(T)


def model(x, t):
    """exact score, class posteriors pi (N x 10), class-conditional scores (10 x N x D)."""
    a = abar[t]
    v = a * lams + (1 - a)                                   # M x D
    P = (x @ Ucat).reshape(len(x), M, D) - np.sqrt(a) * muU  # N x M x D
    logN = -0.5 * np.log(v).sum(1) - 0.5 * (P ** 2 / v).sum(2)  # N x M (const dropped)
    L = logN + logw
    L -= L.max(1, keepdims=True)
    r = np.exp(L); r /= r.sum(1, keepdims=True)              # responsibilities N x M
    W = P / v                                                # N x M x D
    score = -((r[:, :, None] * W).reshape(len(x), -1) @ UcatT)
    pi = np.stack([r[:, cls == c].sum(1) for c in range(10)], 1)
    sc = np.empty((10, len(x), D))
    for c in range(10):
        idx = np.where(cls == c)[0]
        rc = r[:, idx] / np.maximum(pi[:, [c]], 1e-300)
        Wc = W[:, idx, :] * rc[:, :, None]
        sc[c] = -np.einsum("nkd,kde->ne", Wc, Us[idx].transpose(0, 2, 1))
    return score, pi, sc

def run(N, w=0.0, target=None, seed=1):
    """Reuse the same simulated paths across diagnostics within one notebook run."""
    if not (os.environ.get("CACHE_GUIDED") == "1" and N == 800 and w in (1., 2., 4.)):
        return _simulate(N, w, target, seed)
    cache = Path(f"guided_T{T}_w{w:g}_seed{seed}.npz")
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as saved:
            if np.array_equal(saved["target"], target):
                print(f"Reusing {cache.name}")
                return saved["PI"], saved["Q"], saved["pend"]
    PI, Q, pend = _simulate(N, w, target, seed)
    np.savez(cache, PI=PI, Q=Q, pend=pend, target=target)
    return PI, Q, pend


def _simulate(N, w=0.0, target=None, seed=1):
    g = np.random.default_rng(seed)
    x = g.standard_normal((N, D))
    PI = np.empty((T, N, 10), np.float32)   # posterior before each step (index = step number from start)
    Q = np.empty((T, N, 10), np.float32)    # predicted var of the step increment = beta*|grad pi|^2
    for i, t in enumerate(range(T - 1, -1, -1)):
        score, pi, sc = model(x, t)
        gradpi = pi.T[:, :, None] * (sc - score[None])          # 10 x N x D
        PI[i] = pi
        Q[i] = (betas[t] * (gradpi ** 2).sum(2)).T
        s = score
        if w:
            s = score + w * (sc[target, np.arange(N)] - score)
        x = (x + betas[t] * s) / np.sqrt(alphas[t])
        if t > 0:
            x = x + np.sqrt(betas[t]) * g.standard_normal(x.shape)
    _, pi_end, _ = model(x, 0)
    return PI, Q, pi_end.astype(np.float32)

def s_fun(y, w):
    if abs(w - 0.5) < 1e-9:
        return np.log(y)
    return y ** (1 - 2 * w) / (1 - 2 * w)

def min_law_u(start, mn, w):
    """P(min > mn) under BM with drift w/y in its own clock, absorbed at 1 (prob. integral transform)."""
    return (s_fun(start, w) - s_fun(mn, w)) / (s_fun(1.0, w) - s_fun(mn, w))


if __name__ == "__main__":
    out = {}
    t0 = time.time()
    N0 = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    PI, Q, pend = run(N0, seed=1)
    print("unguided run", time.time() - t0, "s")
    final = pend.argmax(1)
    np.savez_compressed("unguided.npz", PI=PI, Q=Q, pend=pend)

    # P1 martingale + clock: z = dpi / sqrt(q), pooled where q is not tiny
    dPI = PI[1:].astype(np.float64) - PI[:-1]
    q = Q[:-1].astype(np.float64)
    mask = q > 1e-10
    z = dPI[mask] / np.sqrt(q[mask])
    out["P1_z_mean"] = float(z.mean()); out["P1_z_var"] = float(z.var())
    out["P1_z_n"] = int(mask.sum())
    # calibration: P(final = c | pi_c in bin) at several steps
    calib = {}
    for step in [500, 700, 800, 900]:
        p = PI[step].astype(np.float64)
        hit = (final[:, None] == np.arange(10)[None]).astype(float)
        bins = np.linspace(0, 1, 11)
        idx = np.clip(np.digitize(p.ravel(), bins) - 1, 0, 9)
        rows = []
        for b in range(10):
            sel = idx == b
            if sel.sum() >= 30:
                rows.append([float(p.ravel()[sel].mean()), float(hit.ravel()[sel].mean()), int(sel.sum())])
        calib[step] = rows
    out["P1_calibration"] = calib

    # P2 drift ratio conditioned on outcome
    pi0 = PI[:-1].astype(np.float64)
    isfin = (final[None, :, None] == np.arange(10)[None, None, :])
    isfin = np.broadcast_to(isfin, pi0.shape)
    sel = isfin & (pi0 > 1e-4) & (pi0 < 0.999)
    out["P2_kappa_final"] = float(dPI[sel].sum() / (q[sel] / pi0[sel]).sum())
    sel2 = (~isfin) & (pi0 > 1e-3) & (pi0 < 1 - 1e-4)
    out["P2_kappa_other"] = float(dPI[sel2].sum() / (q[sel2] / (1 - pi0[sel2])).sum())
    selall = (pi0 > 1e-4) & (pi0 < 0.999)
    out["P2_kappa_unconditioned"] = float(dPI[selall].sum() / (q[selall] / pi0[selall]).sum())
    # binned version for a figure
    bins = np.array([1e-3, 0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.95])
    kb = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        s_ = sel & (pi0 >= lo) & (pi0 < hi)
        kb.append([float(np.sqrt(lo * hi)), float(dPI[s_].sum() / (q[s_] / pi0[s_]).sum()), int(s_.sum())])
    out["P2_kappa_bins"] = kb

    # P4 for unguided paths conditioned on final class (w = 1 law)
    idx_f = np.arange(N0)
    start = PI[0, idx_f, final].astype(np.float64)
    mn = PI[:, idx_f, final].astype(np.float64).min(0)
    end = pend[idx_f, final]
    ok = end > 0.99
    u = min_law_u(start[ok], np.minimum(mn[ok], start[ok]), 1.0)
    out["P4_unguided_KS"] = [float(v) for v in stats.kstest(u, "uniform")]
    out["P4_unguided_n"] = int(ok.sum())
    out["frac_end_confident"] = float(ok.mean())
    np.save("u_unguided.npy", u)

    # decision step: last step where argmax changes
    am = PI.argmax(2)
    chg = (am[1:] != am[:-1])
    last = np.where(chg.any(0), T - 1 - np.argmax(chg[::-1], 0), 0)
    np.save("decision_step.npy", last)
    out["decision_step_quartiles"] = [float(v) for v in np.percentile(last, [25, 50, 75])]

    # P3 guidance with weight w
    for w in [1.0, 2.0, 4.0]:
        Ng = 800
        tgt = np.random.default_rng(int(10 * w)).integers(0, 10, Ng)
        PIg, Qg, pendg = run(Ng, w=w, target=tgt, seed=int(100 + w))
        ar = np.arange(Ng)
        p = PIg[:, ar, tgt].astype(np.float64)               # T x Ng
        qq = Qg[:, ar, tgt].astype(np.float64)
        dp = p[1:] - p[:-1]
        m_ = (p[:-1] > 1e-4) & (p[:-1] < 0.999)
        kappa = dp[m_].sum() / (qq[:-1][m_] / p[:-1][m_]).sum()
        acc = float((pendg.argmax(1) == tgt).mean())
        st = p[0]; mn = p.min(0); en = pendg[ar, tgt]
        ok = en > 0.99
        u = min_law_u(st[ok], np.minimum(mn[ok], st[ok]), w)
        ks = stats.kstest(u, "uniform")
        out[f"P3_w{w:g}"] = {"kappa": float(kappa), "pred_delta": 2 * w + 1, "acc": acc,
                             "P4_KS": [float(ks.statistic), float(ks.pvalue)], "n_min": int(ok.sum())}
        np.save(f"u_w{w:g}.npy", u)
        print(w, out[f"P3_w{w:g}"], time.time() - t0)

    json.dump(out, open("results.json", "w"), indent=1)
    print("Unguided drift, final and other classes:", out["P2_kappa_final"], out["P2_kappa_other"])
    print("Last class change, quartiles:", out["decision_step_quartiles"])
