# === Experiment 2c: Bessel drift against the union of the one-step and the fluctuation checks ===
# The union flags a group if either check flags it, with ONE threshold set so that the union as a whole
# raises a false alarm in 5% of honest calibration groups (each part's empirical p-value; union = min of them).
# Thresholds and per-bin variances come from a separate calibration set of honest paths; false alarms are
# measured on an independent honest test set; spoiled helpers are tested on new, disjoint groups of 25 and 50
# paths; the Bessel drift and the union always see the same groups.
# Only the two spoilings where the checks differ are used: overconfidence and "small values, big gradients".
# Compute is counted per path in denoiser calls: a helper (classifier) forward costs C_F, a value with its
# gradient costs C_G. A: no guidance. B: guidance w = 2 by the helper itself.
import matplotlib.pyplot as plt
try:
    Gen
except NameError:
    exec((SRC / "ideal_lab.py").read_text(encoding="utf-8"))

RUN = ("A", "B")
G = Gen(D=40, K=4, schedule="linear", T=1000)
T = G.T
N_CAL, N_TEST, BATCH, R_CAL, ALPHA = 2000, 3000, 500, 1000, 0.05
W_B = 2.0
NBLK, CONF = 10, np.array([0.05, 0.2, 0.5, 0.8, 0.95])
P_LO, P_HI = 1e-4, 0.999
C_F = 0.14          # helper forward = 0.14 denoiser call (measured on a T4); replace by cell_cost_timing.py output
C_G = 3 * C_F       # value + gradient ~ forward + backward (assumed 2x forward); also replace by the measured value
SIZES = (25, 50)


class Helper:
    def __init__(self, kind, gamma=None, eps=0.0, k=0.0, seed=0):
        self.kind, self.gamma, self.eps, self.k = kind, gamma, eps, k
        if kind == "wiggle":
            rg = np.random.default_rng(seed)
            U = rg.standard_normal((10, G.D)); self.U = U / np.linalg.norm(U, axis=1, keepdims=True)
            self.ph = rg.uniform(0, 2 * np.pi, 10)

    def _p(self, pi, x, step):
        lp = np.log(np.maximum(pi, 1e-300))
        if self.kind == "sharpen":
            lp = self.gamma(step) * lp
        elif self.kind == "wiggle":
            lp = lp + self.eps * np.sin(self.k * (x @ self.U.T) + self.ph)
        lp = lp - lp.max(1, keepdims=True); p = np.exp(lp)
        return p / p.sum(1, keepdims=True)

    def value(self, pi, x, step):
        return pi if self.kind == "honest" else self._p(pi, x, step)

    def full(self, pi, g, x, step):
        if self.kind == "honest":
            return pi, g
        pt = self._p(pi, x, step)
        if self.kind == "sharpen":
            return pt, self.gamma(step) * (g - np.einsum("nk,knd->nd", pt, g)[None])
        arg = self.k * (x @ self.U.T) + self.ph
        gl = g + (self.eps * self.k * np.cos(arg)).T[:, :, None] * self.U[:, None, :]
        return pt, gl - np.einsum("nk,knd->nd", pt, gl)[None]


HELPERS = {"honest": Helper("honest"),
           "overconfident (x1.25 logits)": Helper("sharpen", gamma=lambda i: 1.25),
           "small values, big gradients": Helper("wiggle", eps=0.02, k=30.0, seed=5)}
SPOILED = [h for h in HELPERS if h != "honest"]


def pi_only(x, t):
    a = G.abar[t]; N = len(x)
    v = a * G.lams + (1 - a)
    P = (x @ G.Ucat).reshape(N, G.M, G.D) - np.sqrt(a) * G.muU
    L = -0.5 * np.log(v).sum(1) - 0.5 * (P ** 2 / v).sum(2) + G.logw
    L -= L.max(1, keepdims=True); r = np.exp(L); r /= r.sum(1, keepdims=True)
    return np.stack([r[:, i].sum(1) for i in G.cls_idx], 1)


def run_paths(N, seed, helpers, w=0.0, target=None):
    rg = np.random.default_rng(seed); ar = np.arange(N)
    x = rg.standard_normal((N, G.D))
    rec = {k: {"PI": np.empty((T, N, 10), np.float32), "Q": np.empty((T, N, 10), np.float32)} for k in helpers}
    first = next(iter(helpers))
    if w:
        rec[first]["NAT"] = np.empty((T, N, 10), np.float32)
    score, pi, sc = G.model(x, T - 1)
    for i, t in enumerate(range(T - 1, -1, -1)):
        g = sc - score[None]
        for k, h in helpers.items():
            pt, gt = h.full(pi, g, x, i)
            rec[k]["PI"][i] = pt
            rec[k]["Q"][i] = (G.betas[t] * ((pt.T[:, :, None] * gt) ** 2).sum(2)).T
        z = rg.standard_normal(x.shape) if t > 0 else 0.0
        base = (x + G.betas[t] * score) / np.sqrt(G.alphas[t]) + np.sqrt(G.betas[t]) * z
        if w:
            rec[first]["NAT"][i] = helpers[first].value(pi_only(base, max(t - 1, 0)), base, i + 1)
            x = base + (w * G.betas[t] / np.sqrt(G.alphas[t])) * gt[target, ar]
        else:
            x = base
        score, pi, sc = G.model(x, max(t - 1, 0))
    for k, h in helpers.items():
        rec[k]["pend"] = h.value(pi, x, T).astype(np.float32)
    return rec, pi.argmax(1)


def bins_tc(P):
    blk = (np.arange(P.shape[0]) * NBLK // P.shape[0]).reshape(-1, *([1] * (P.ndim - 1)))
    return blk * 6 + np.digitize(P, CONF)


def per_path(r, b, mask, nb):
    N = r.shape[1]
    j = np.broadcast_to(np.arange(N).reshape(1, N, *([1] * (r.ndim - 2))), r.shape)
    sel = mask & np.isfinite(r)
    idx = j[sel].astype(np.int64) * nb + b[sel]
    S = np.bincount(idx, weights=r[sel], minlength=N * nb).reshape(N, nb)
    C = np.bincount(idx, minlength=N * nb).reshape(N, nb).astype(np.float64)
    return [S, C]


def stats_A(rk, final):
    PI = rk["PI"].astype(np.float64); Q = rk["Q"].astype(np.float64)
    full = np.concatenate([PI, rk["pend"][None].astype(np.float64)], 0)
    d = full[1:] - full[:-1]
    inr = (PI > P_LO) & (PI < P_HI)
    b = bins_tc(PI)
    fin = final[None, :, None] == np.arange(10)[None, None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        return {"one-step": per_path(d, b, inr, 60),
                "fluctuation": per_path(d * d / Q - 1, b, inr & (Q > 1e-10), 60),
                "Bessel drift": per_path(np.where(fin, d - Q / PI, d + Q / (1 - PI)), b + 60 * fin, inr, 120),
                "Bessel drift, no gradient": per_path(np.where(fin, d - d * d / PI, d + d * d / (1 - PI)), b + 60 * fin, inr, 120)}


def stats_B(rk, tgt):
    N = rk["PI"].shape[1]; a = np.arange(N)
    p = rk["PI"][:, a, tgt].astype(np.float64); q = rk["Q"][:, a, tgt].astype(np.float64)
    nat = rk["NAT"][:, a, tgt].astype(np.float64) - p
    full = np.concatenate([p, rk["pend"][None, a, tgt].astype(np.float64)], 0)
    d = full[1:] - full[:-1]
    inr = (p > P_LO) & (p < P_HI)
    b = bins_tc(p)
    with np.errstate(divide="ignore", invalid="ignore"):
        return {"one-step": per_path(nat, b, inr, 60),
                "fluctuation": per_path(nat * nat / q - 1, b, inr & (q > 1e-10), 60),
                "Bessel drift": per_path(d - W_B * q / p, b, inr, 60),
                "Bessel drift, no gradient": per_path(d - W_B * d * d / p, b, inr, 60)}


def collect(setting, N, seed, helpers, tgt=None):
    acc = {k: None for k in helpers}
    for b0 in range(0, N, BATCH):
        nb = min(BATCH, N - b0)
        if setting == "A":
            rec, fin = run_paths(nb, seed + b0, helpers)
            parts = {k: stats_A(rec[k], fin) for k in helpers}
        else:
            parts = {k: stats_B(run_paths(nb, seed + b0, {k: helpers[k]}, w=W_B, target=tgt[b0:b0 + nb])[0][k],
                                tgt[b0:b0 + nb]) for k in helpers}
        for k, st in parts.items():
            acc[k] = st if acc[k] is None else {tk: [np.concatenate([x_, y_]) for x_, y_ in zip(acc[k][tk], v)]
                                                 for tk, v in st.items()}
        print(f"   {setting}: {b0 + nb}/{N} paths ({time.time() - t0:.0f} s)", flush=True)
    return acc


def bin_variance(S, C):
    tot = C.sum(0)
    m = np.where(tot > 0, S.sum(0) / np.maximum(tot, 1), 0.0)
    return np.where(tot > 0, ((S - m * C) ** 2).sum(0) / np.maximum(tot, 1), np.nan)


def zstat(st, groups, tau2):
    S, C = st
    Sg, Cg, NP = S[groups].sum(1), C[groups].sum(1), (C[groups] > 0).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        var = tau2[None] / Cg
        m = Sg / Cg
        ok = (Cg >= 20) & (NP >= 5) & np.isfinite(var) & (var > 0)
        t = np.where(ok, m * m / var, 0.0).sum(1)
        k = ok.sum(1)
        z = ((t / k) ** (1 / 3) - (1 - 2 / (9 * k))) / np.sqrt(2 / (9 * k))
    return np.where(k > 0, z, np.nan)


def pval(z, ref):
    """empirical upper-tail p-value of z against honest calibration values ref."""
    ref = np.sort(ref[np.isfinite(ref)])
    return np.where(np.isfinite(z), (1 + len(ref) - np.searchsorted(ref, z, side="left")) / (1 + len(ref)), np.nan)


def wilson(x, n):
    if n == 0:
        return (np.nan, np.nan, np.nan)
    p = x / n; zc = 1.96
    c = (p + zc * zc / (2 * n)) / (1 + zc * zc / n)
    hw = zc * np.sqrt(p * (1 - p) / n + zc * zc / (4 * n * n)) / (1 + zc * zc / n)
    return (p, c - hw, c + hw)


def cost_per_path(setting):
    """denoiser-call units per path: generation plus what each check needs."""
    if setting == "A":
        return {"Bessel drift": T + T * C_G + C_F,            # values and gradients on the path + the final label
                "union": T + T * C_G,                        # values (one-step) and gradients (fluctuation)
                "Bessel drift, no gradient": T + T * C_F + C_F}
    return {"Bessel drift": T + T * C_G,                     # guidance already pays for values and gradients
            "union": T + T * C_G + T * C_F,                  # plus the helper's value at the unpushed state
            "Bessel drift, no gradient": T + T * C_G}


def analyse(setting, cal, test):
    cost = cost_per_path(setting)
    n_eq = {n: int(round(n * cost["Bessel drift"] / cost["union"])) for n in SIZES}
    tau2 = {tk: bin_variance(*cal["honest"][tk]) for tk in cal["honest"]}
    rg = np.random.default_rng(5)
    res = {"cost": cost, "n_equal_compute_union": n_eq, "rows": {}}
    flags = {}
    for n in sorted(set(SIZES) | set(n_eq.values())):
        cg = np.stack([rg.choice(N_CAL, n, replace=False) for _ in range(R_CAL)])
        zc = {tk: zstat(cal["honest"][tk], cg, tau2[tk]) for tk in tau2}
        thr = {tk: np.nanquantile(zc[tk], 1 - ALPHA) for tk in tau2}
        u_cal = np.fmin(pval(zc["one-step"], zc["one-step"]), pval(zc["fluctuation"], zc["fluctuation"]))
        c_union = np.nanquantile(u_cal, ALPHA)                          # union threshold on min p-value
        tg = np.arange(N_TEST // n * n).reshape(-1, n)
        for hk in HELPERS:
            z = {tk: zstat(test[hk][tk], tg, tau2[tk]) for tk in tau2}
            u = np.fmin(pval(z["one-step"], zc["one-step"]), pval(z["fluctuation"], zc["fluctuation"]))
            f = {tk: np.where(np.isfinite(z[tk]), z[tk] > thr[tk], np.nan) for tk in tau2}
            f["union"] = np.where(np.isfinite(u), u <= c_union, np.nan)
            for tk, v in f.items():
                flags[(hk, tk, n)] = v
                ok = np.isfinite(v)
                p, lo, hi = wilson(int(np.nansum(v)), int(ok.sum()))
                res["rows"][f"{hk}|{tk}|{n}"] = dict(rate=float(p), ci=[float(lo), float(hi)], took_place=float(ok.mean()),
                                                     groups=int(len(v)))
        res["rows"][f"union_level|{n}"] = dict(min_p_threshold=float(c_union))
    diffs = {}
    for hk in SPOILED:
        for n in SIZES:
            a_, b_ = flags[(hk, "Bessel drift", n)], flags[(hk, "union", n)]
            ok = np.isfinite(a_) & np.isfinite(b_)
            dd = a_[ok] - b_[ok]
            bt = [dd[rg.integers(0, len(dd), len(dd))].mean() for _ in range(4000)]
            diffs[f"{hk}|{n}"] = dict(diff=float(dd.mean()), ci=[float(np.quantile(bt, 0.025)), float(np.quantile(bt, 0.975))],
                                      drift_only=int(((a_ == 1) & (b_ == 0))[ok].sum()), union_only=int(((a_ == 0) & (b_ == 1))[ok].sum()),
                                      groups=int(ok.sum()))
            r1, r2 = res["rows"][f"{hk}|Bessel drift|{n}"], res["rows"][f"{hk}|union|{n_eq[n]}"]
            se = np.sqrt(r1["rate"] * (1 - r1["rate"]) / r1["groups"] + r2["rate"] * (1 - r2["rate"]) / r2["groups"])
            diffs[f"{hk}|{n}|equal_compute"] = dict(union_paths=n_eq[n], union_rate=r2["rate"], diff=r1["rate"] - r2["rate"],
                                                    ci=[r1["rate"] - r2["rate"] - 1.96 * se, r1["rate"] - r2["rate"] + 1.96 * se])
    res["diff"] = diffs
    return res


def report(setting, res):
    print(f"\n===== {setting}: {'no guidance' if setting == 'A' else f'guidance w = {W_B:g} by the helper'} =====")
    c = res["cost"]
    print("cost per path, denoiser calls: " + ", ".join(f"{k} {v:.0f}" for k, v in c.items())
          + f"  (union / Bessel drift = {c['union'] / c['Bessel drift']:.3f})")
    for n in SIZES:
        r = lambda hk, tk: res["rows"][f"{hk}|{tk}|{n}"]
        print(f"\nn = {n} paths; the union raises an alarm when the smaller of its two p-values is <= "
              f"{res['rows'][f'union_level|{n}']['min_p_threshold']:.3f}")
        for hk in HELPERS:
            cells = [f"{tk} {r(hk, tk)['rate']:.2f} [{r(hk, tk)['ci'][0]:.2f},{r(hk, tk)['ci'][1]:.2f}]"
                     for tk in ("Bessel drift", "union", "one-step", "fluctuation", "Bessel drift, no gradient")]
            lab = "false alarms (honest, independent set)" if hk == "honest" else hk
            print(f"  {lab:40s} " + "; ".join(cells))
        for hk in SPOILED:
            d = res["diff"][f"{hk}|{n}"]; e = res["diff"][f"{hk}|{n}|equal_compute"]
            print(f"  {hk:40s} Bessel drift minus union, same groups: {d['diff']:+.2f} [{d['ci'][0]:+.2f},{d['ci'][1]:+.2f}]"
                  f" (groups caught only by drift {d['drift_only']}, only by union {d['union_only']}, of {d['groups']});"
                  f" at equal compute the union gets {e['union_paths']} paths: {e['union_rate']:.2f},"
                  f" difference {e['diff']:+.2f} [{e['ci'][0]:+.2f},{e['ci'][1]:+.2f}]")


t0 = time.time()
RESULTS = {}
for setting in RUN:
    if setting == "A":
        cal = collect("A", N_CAL, 10_000, {"honest": HELPERS["honest"]})
        test = collect("A", N_TEST, 50_000, HELPERS)
    else:
        cal = collect("B", N_CAL, 30_000, {"honest": HELPERS["honest"]}, tgt=np.random.default_rng(30_000).integers(0, 10, N_CAL))
        test = collect("B", N_TEST, 60_000, HELPERS, tgt=np.random.default_rng(60_000).integers(0, 10, N_TEST))
    RESULTS[setting] = analyse(setting, cal, test)
    report(setting, RESULTS[setting])
    json.dump(RESULTS, open(OUT / "results_exp2c_union.json", "w"), indent=1, default=float)

fig, ax = plt.subplots(1, len(RESULTS), figsize=(6.5 * len(RESULTS), 3.8), squeeze=False)
for c, (setting, res) in enumerate(RESULTS.items()):
    labels, x0 = [], 0
    for hk in SPOILED:
        for n in SIZES:
            for j, (tk, key, col) in enumerate([("Bessel drift", f"{hk}|Bessel drift|{n}", "#d62728"),
                                                 ("union", f"{hk}|union|{n}", "#2a6fdb"),
                                                 ("union, equal compute", f"{hk}|union|{res['n_equal_compute_union'][n]}", "#9ecae1")]):
                r = res["rows"][key]
                ax[0, c].bar(x0 + j * 0.27, r["rate"], 0.25, color=col, label=tk if x0 == 0 else None)
                ax[0, c].errorbar(x0 + j * 0.27, r["rate"], yerr=[[max(r["rate"] - r["ci"][0], 0)], [max(r["ci"][1] - r["rate"], 0)]],
                                  fmt="none", color="k", capsize=2)
            labels.append((x0 + 0.27, f"{hk.split(' (')[0][:14]}\nn={n}"))
            x0 += 1
    ax[0, c].axhline(ALPHA, color="grey", lw=0.8)
    ax[0, c].set_xticks([p for p, _ in labels]); ax[0, c].set_xticklabels([l for _, l in labels], fontsize=8)
    ax[0, c].set_ylim(0, 1.05); ax[0, c].set_ylabel("share of groups flagged")
    ax[0, c].set_title(f"{setting}: {'no guidance' if setting == 'A' else 'guidance w=2'}", fontsize=10)
ax[0, 0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "exp2c_union.png", dpi=150); plt.show()
print(f"\ntotal {time.time() - t0:.0f} s; saved results_exp2c_union.json and exp2c_union.png")
