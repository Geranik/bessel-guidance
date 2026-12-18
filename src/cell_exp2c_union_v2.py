# === Experiment 2c: Bessel drift against the union of the one-step and the fluctuation checks ===
# The union flags a group if either check flags it, with ONE threshold for the union as a whole
# (each part's empirical p-value; union = min of them).
# Version 2 (after review): false alarms are aligned before power is compared.
#   * three separate sets of honest paths: per-bin variances (VAR), thresholds (THR, resampled groups),
#     and a check of false alarms on new honest paths (HON, disjoint groups);
#   * power is compared twice: (i) with the THR thresholds, next to the false alarms they really give on HON;
#     (ii) at matched false alarms: each check's threshold is set to 5% on the HON groups themselves, and
#     the bootstrap re-estimates these thresholds together with the spoiled groups;
#   * every difference is paired: the two checks see the same groups, and at equal compute the smaller group
#     is the first part of the larger one (blocks), so the dependence is kept in the bootstrap over blocks.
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
N_VAR, N_THR, N_HON, N_SPOIL, BATCH, R_CAL, ALPHA, N_BOOT = 2000, 4000, 4000, 3000, 500, 2000, 0.05, 2000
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
                "one-step": T + T * C_F,
                "fluctuation": T + T * C_G,
                "Bessel drift, no gradient": T + T * C_F + C_F}
    return {"Bessel drift": T + T * C_G,                     # guidance already pays for values and gradients
            "union": T + T * C_G + T * C_F,                  # plus the helper's value at the unpushed state
            "one-step": T + T * C_G + T * C_F,
            "fluctuation": T + T * C_G + T * C_F,
            "Bessel drift, no gradient": T + T * C_G}


CHECKS = ("one-step", "fluctuation", "Bessel drift", "Bessel drift, no gradient")
PAIRS = (("union", "same"), ("union", "equal"), ("one-step", "same"), ("one-step", "equal"),
         ("Bessel drift, no gradient", "same"))


def zs_all(st, groups, tau2):
    return {tk: zstat(st[tk], groups, tau2[tk]) for tk in CHECKS}


def flags_cal(z, n, TH):
    """flags with the THR thresholds (set on the separate honest set)."""
    f = {tk: np.where(np.isfinite(z[tk]), z[tk] > TH[n][tk], np.nan) for tk in CHECKS}
    u = np.fmin(pval(z["one-step"], TH[n]["ref_one"]), pval(z["fluctuation"], TH[n]["ref_fl"]))
    f["union"] = np.where(np.isfinite(u), u <= TH[n]["union"], np.nan)
    return f


def flags_matched(zh, zs_, hi, si):
    """flags of the spoiled groups si, thresholds set to ALPHA false alarms on the honest groups hi."""
    f = {}
    for tk in CHECKS:
        thr = np.nanquantile(zh[tk][hi], 1 - ALPHA)
        v = zs_[tk][si]
        f[tk] = np.where(np.isfinite(v), v > thr, np.nan)
    r1, r2 = zh["one-step"][hi], zh["fluctuation"][hi]
    c = np.nanquantile(np.fmin(pval(r1, r1), pval(r2, r2)), ALPHA)
    u = np.fmin(pval(zs_["one-step"][si], r1), pval(zs_["fluctuation"][si], r2))
    f["union"] = np.where(np.isfinite(u), u <= c, np.nan)
    return f


def blocks(N, nb):
    return np.arange(N // nb * nb).reshape(-1, nb)


def analyse(setting, var, thr, hon, spo):
    cost = cost_per_path(setting)
    tau2 = {tk: bin_variance(*var["honest"][tk]) for tk in CHECKS}
    rg = np.random.default_rng(5)
    N_h = hon["honest"]["one-step"][0].shape[0]
    N_s = spo[SPOILED[0]]["one-step"][0].shape[0]
    neq = {(other, n): int(round(n * cost["Bessel drift"] / cost[other])) for other in ("union", "one-step") for n in SIZES}
    sizes = sorted(set(SIZES) | set(neq.values()))
    TH = {}
    for n in sizes:                                   # thresholds from THR: resampled groups of each size
        cg = np.stack([rg.choice(N_THR, n, replace=False) for _ in range(R_CAL)])
        zc = zs_all(thr["honest"], cg, tau2)
        TH[n] = {tk: float(np.nanquantile(zc[tk], 1 - ALPHA)) for tk in CHECKS}
        TH[n]["ref_one"], TH[n]["ref_fl"] = zc["one-step"], zc["fluctuation"]
        TH[n]["union"] = float(np.nanquantile(np.fmin(pval(zc["one-step"], zc["one-step"]),
                                                      pval(zc["fluctuation"], zc["fluctuation"])), ALPHA))
    res = {"cost": cost, "neq": {f"{k[0]}|{k[1]}": v for k, v in neq.items()}, "N_hon": N_h, "N_spoiled": N_s,
           "thresholds": {str(n): {tk: TH[n][tk] for tk in CHECKS + ("union",)} for n in sizes},
           "calibrated": {}, "pairs": {}}
    for n in sizes:                                   # (i) false alarms on HON, power on the spoiled sets
        for hk, st, N_ in [("honest", hon["honest"], N_h)] + [(h, spo[h], N_s) for h in SPOILED]:
            f = flags_cal(zs_all(st, blocks(N_, n), tau2), n, TH)
            for tk, v in f.items():
                ok = np.isfinite(v)
                p_, lo, hi_ = wilson(int(np.nansum(v)), int(ok.sum()))
                res["calibrated"][f"{hk}|{tk}|{n}"] = dict(rate=p_, ci=[lo, hi_], groups=int(ok.sum()))
    for hk in SPOILED:                                # paired differences: Bessel drift on n paths vs another check
        for n in SIZES:
            for other, mode in PAIRS:
                n2 = n if mode == "same" else neq[(other, n)]
                nb = max(n, n2)
                bh, bs = blocks(N_h, nb), blocks(N_s, nb)
                zh1, zh2 = zs_all(hon["honest"], bh[:, :n], tau2), zs_all(hon["honest"], bh[:, :n2], tau2)
                zs1, zs2 = zs_all(spo[hk], bs[:, :n], tau2), zs_all(spo[hk], bs[:, :n2], tau2)
                f1, f2 = flags_cal(zs1, n, TH)["Bessel drift"], flags_cal(zs2, n2, TH)[other]
                g1, g2 = flags_cal(zh1, n, TH)["Bessel drift"], flags_cal(zh2, n2, TH)[other]
                ok = np.isfinite(f1) & np.isfinite(f2)
                d = f1[ok] - f2[ok]
                bt = np.array([d[rg.integers(0, len(d), len(d))].mean() for _ in range(N_BOOT)])
                cal = dict(drift=float(np.nanmean(f1)), other=float(np.nanmean(f2)), diff=float(d.mean()),
                           ci=[float(np.quantile(bt, 0.025)), float(np.quantile(bt, 0.975))],
                           fpr_drift=float(np.nanmean(g1)), fpr_other=float(np.nanmean(g2)), groups=int(ok.sum()))
                Gh, Gs = len(bh), len(bs)
                m1 = flags_matched(zh1, zs1, np.arange(Gh), np.arange(Gs))["Bessel drift"]
                m2 = flags_matched(zh2, zs2, np.arange(Gh), np.arange(Gs))[other]
                okm = np.isfinite(m1) & np.isfinite(m2)
                bt = []
                for _ in range(N_BOOT):                 # honest groups (thresholds) and spoiled groups resampled together
                    hi_, si_ = rg.integers(0, Gh, Gh), rg.integers(0, Gs, Gs)
                    a1 = flags_matched(zh1, zs1, hi_, si_)["Bessel drift"]
                    a2 = flags_matched(zh2, zs2, hi_, si_)[other]
                    o = np.isfinite(a1) & np.isfinite(a2)
                    bt.append((a1[o] - a2[o]).mean())
                mat = dict(drift=float(np.nanmean(m1)), other=float(np.nanmean(m2)), diff=float((m1[okm] - m2[okm]).mean()),
                           ci=[float(np.nanquantile(bt, 0.025)), float(np.nanquantile(bt, 0.975))],
                           honest_groups=Gh, spoiled_groups=Gs)
                res["pairs"][f"{hk}|{n}|{other}|{mode}"] = dict(n_other=n2, calibrated=cal, matched=mat)
    return res


def report(setting, res):
    print(f"\n===== {setting}: {'no guidance' if setting == 'A' else f'guidance w = {W_B:g} by the helper'} =====")
    c = res["cost"]
    print("cost per path, denoiser calls: " + ", ".join(f"{k} {v:.0f}" for k, v in c.items()))
    print(f"honest sets: variances {N_VAR}, thresholds {N_THR} (resampled groups), false-alarm check {res['N_hon']}"
          f" new paths (disjoint groups); spoiled: {res['N_spoiled']} paths per helper")
    allc = CHECKS + ("union",)
    for n in SIZES:
        r = lambda hk, tk: res["calibrated"][f"{hk}|{tk}|{n}"]
        print(f"\nn = {n}: false alarms on new honest paths (target 5%) with the thresholds from the separate set:")
        print("  " + "; ".join(f"{tk} {r('honest', tk)['rate']:.3f} [{r('honest', tk)['ci'][0]:.3f},{r('honest', tk)['ci'][1]:.3f}]"
                                for tk in allc))
        for hk in SPOILED:
            print(f"  caught, {hk}: " + "; ".join(f"{tk} {r(hk, tk)['rate']:.2f}" for tk in allc))
    print("\nBessel drift minus another check (share of groups caught), paired over the same blocks:")
    for key, v in res["pairs"].items():
        hk, n, other, mode = key.split("|")
        cal, mat = v["calibrated"], v["matched"]
        lab = f"{other}" + (f" on {v['n_other']} paths (equal compute)" if mode == "equal" else " (same groups)")
        print(f"  {hk[:28]:28s} n={n:>2s} vs {lab:45s} separate thresholds: {cal['drift']:.2f} vs {cal['other']:.2f},"
              f" {cal['diff']:+.3f} [{cal['ci'][0]:+.3f},{cal['ci'][1]:+.3f}] (false alarms {cal['fpr_drift']:.3f} vs"
              f" {cal['fpr_other']:.3f});  matched 5%: {mat['drift']:.2f} vs {mat['other']:.2f},"
              f" {mat['diff']:+.3f} [{mat['ci'][0]:+.3f},{mat['ci'][1]:+.3f}]")


t0 = time.time()
RESULTS = {}
for setting in RUN:
    hh = {"honest": HELPERS["honest"]}
    if setting == "A":
        var = collect("A", N_VAR, 110_000, hh)
        thr = collect("A", N_THR, 120_000, hh)
        test = collect("A", N_HON, 150_000, HELPERS)
        hon, spo = test, test
    else:
        tg = lambda seed, n: np.random.default_rng(seed).integers(0, 10, n)
        var = collect("B", N_VAR, 130_000, hh, tgt=tg(130_000, N_VAR))
        thr = collect("B", N_THR, 140_000, hh, tgt=tg(140_000, N_THR))
        hon = collect("B", N_HON, 160_000, hh, tgt=tg(160_000, N_HON))
        spo = collect("B", N_SPOIL, 170_000, {k: HELPERS[k] for k in SPOILED}, tgt=tg(170_000, N_SPOIL))
    RESULTS[setting] = analyse(setting, var, thr, hon, spo)
    report(setting, RESULTS[setting])
    json.dump(RESULTS, open(OUT / "results_exp2c_union.json", "w"), indent=1, default=float)

SHORT = {"overconfident (x1.25 logits)": "overconfident", "small values, big gradients": "gradients only"}
fig, ax = plt.subplots(1, len(RESULTS), figsize=(7.2 * len(RESULTS), 6.2), squeeze=False)
for c_, (setting, res) in enumerate(RESULTS.items()):
    labels = []
    for j, (key, v) in enumerate(res["pairs"].items()):
        hk, n, other, mode = key.split("|")
        cal, mat = v["calibrated"], v["matched"]
        y = -j
        ax[0, c_].errorbar(mat["diff"], y, xerr=[[max(mat["diff"] - mat["ci"][0], 0)], [max(mat["ci"][1] - mat["diff"], 0)]],
                           fmt="o", color="#1f3f9a", ms=5, capsize=2, label="matched 5% false alarms" if j == 0 else None)
        ax[0, c_].errorbar(cal["diff"], y - 0.3, xerr=[[max(cal["diff"] - cal["ci"][0], 0)], [max(cal["ci"][1] - cal["diff"], 0)]],
                           fmt="s", color="#9a9a9a", mfc="white", ms=4, capsize=2,
                           label="thresholds from the separate set" if j == 0 else None)
        oth = {"union": "union", "one-step": "one-step", "Bessel drift, no gradient": "drift, no gradient"}[other]
        labels.append((y - 0.15, f"{SHORT[hk]}, n={n}: vs {oth}" + (f" ({v['n_other']} paths)" if mode == "equal" else "")))
    ax[0, c_].axvline(0, color="k", lw=0.8)
    ax[0, c_].set_yticks([p for p, _ in labels]); ax[0, c_].set_yticklabels([l for _, l in labels], fontsize=7)
    ax[0, c_].set_xlabel("Bessel drift minus the other check (share of groups caught), 95% interval")
    ax[0, c_].set_title(f"{setting}: {'no guidance' if setting == 'A' else 'guidance w=2'}", fontsize=10)
ax[0, 0].legend(fontsize=8, loc="lower left")
fig.tight_layout(); fig.savefig(OUT / "exp2c_union.png", dpi=150); plt.show()
print(f"\ntotal {time.time() - t0:.0f} s; saved results_exp2c_union.json and exp2c_union.png")
