# === Experiment 2b: does the Bessel drift catch helper errors better? Clean rerun ===
# Changes against experiment 2:
#  * thresholds and per-bin variances come from a separate calibration set of honest paths (its cost is stated);
#    the false alarm rate is then measured on an independent honest test set;
#  * every check is run on new, disjoint groups of 25 and 50 paths; all checks see the same groups;
#  * a check that cannot be computed on a group (too little data) is counted as undefined, not hidden:
#    we print the share of groups where the check took place and the detection rate among them;
#  * one-step and Bessel checks use the same confidence range (1e-4 < pi < 0.999) and the same bins
#    (10 time blocks x 6 confidence bins); the Bessel drift also splits by outcome (final / other class);
#    to see what the outcome label alone adds, there is a Bessel drift with the empirical clock (dpi^2,
#    no gradients) next to the one with the gradient clock (beta*|grad pi|^2);
#  * compute is counted: helper values, helper gradients, denoiser calls; an equal-compute comparison is added;
#  * the minimum test is inspected: how many tests took place, and how much of the watched path was spoiled.
# A: no guidance (all helpers watch the same paths). B: guidance w = 2 by the helper itself.
import matplotlib.pyplot as plt
try:
    Gen
except NameError:
    exec((SRC / "ideal_lab.py").read_text(encoding="utf-8"))

RUN = ("A", "B")
G = Gen(D=40, K=4, schedule="linear", T=1000)
T = G.T
N_CAL, N_TEST, BATCH, R_CAL = 2000, 3000, 500, 500
W_B, B_STOP = 2.0, 0.5
NBLK, CONF, CAL_STEPS = 10, np.array([0.05, 0.2, 0.5, 0.8, 0.95]), (300, 400, 500, 600, 700)
P_LO, P_HI = 1e-4, 0.999
C_F = 0.14          # one helper (classifier) forward = 0.14 denoiser call, as measured on a T4
C_G = 3 * C_F       # value + gradient ~ forward + backward
BASE_SIZES = (25, 50)


class Helper:
    """kind: honest | sharpen (gamma per step) | wiggle (small values, big gradients)."""

    def __init__(self, kind, gamma=None, eps=0.0, k=0.0, seed=0, region=None):
        self.kind, self.gamma, self.eps, self.k = kind, gamma, eps, k
        self.region = region or (lambda i: kind != "honest")      # step -> spoiled here?
        if kind == "wiggle":
            rg = np.random.default_rng(seed)
            U = rg.standard_normal((10, G.D)); self.U = U / np.linalg.norm(U, axis=1, keepdims=True)
            self.ph = rg.uniform(0, 2 * np.pi, 10)

    def _logp(self, pi, x, step):
        lp = np.log(np.maximum(pi, 1e-300))
        if self.kind == "sharpen":
            lp = self.gamma(step) * lp
        elif self.kind == "wiggle":
            lp = lp + self.eps * np.sin(self.k * (x @ self.U.T) + self.ph)
        lp = lp - lp.max(1, keepdims=True)
        p = np.exp(lp)
        return p / p.sum(1, keepdims=True)

    def value(self, pi, x, step):
        return pi if self.kind == "honest" else self._logp(pi, x, step)

    def full(self, pi, g, x, step):
        """values and grad log pi~ (10, N, D), from the exact pi and g = grad log pi."""
        if self.kind == "honest":
            return pi, g
        pt = self._logp(pi, x, step)
        if self.kind == "sharpen":
            gm = self.gamma(step)
            return pt, gm * (g - np.einsum("nk,knd->nd", pt, g)[None])
        arg = self.k * (x @ self.U.T) + self.ph
        gl = g + (self.eps * self.k * np.cos(arg)).T[:, :, None] * self.U[:, None, :]
        return pt, gl - np.einsum("nk,knd->nd", pt, gl)[None]


HELPERS = {
    "honest": Helper("honest"),
    "overconfident (x1.25 logits)": Helper("sharpen", gamma=lambda i: 1.25),
    "error only mid-generation": Helper("sharpen", gamma=lambda i: 1.6 if 400 <= i < 600 else 1.0,
                                        region=lambda i: 400 <= i < 600),
    "sign flips (over early, under late)": Helper("sharpen", gamma=lambda i: 1.25 if i < 500 else 0.8),
    "small values, big gradients": Helper("wiggle", eps=0.02, k=30.0, seed=5),
}
SPOILED = [h for h in HELPERS if h != "honest"]
TCOL = {"one-step": "#2a6fdb", "fluctuation": "#e07b00", "calibration": "#7f7f7f",
        "Bessel drift, no gradient": "#2e9e4f", "Bessel minimum": "#9467bd"}
SHORT = {"overconfident (x1.25 logits)": "overconfident", "error only mid-generation": "mid-generation only",
         "sign flips (over early, under late)": "sign flips", "small values, big gradients": "gradients only"}


def pi_only(x, t):
    """exact class posterior without the scores (cheap)."""
    a = G.abar[t]; N = len(x)
    v = a * G.lams + (1 - a)
    P = (x @ G.Ucat).reshape(N, G.M, G.D) - np.sqrt(a) * G.muU
    L = -0.5 * np.log(v).sum(1) - 0.5 * (P ** 2 / v).sum(2) + G.logw
    L -= L.max(1, keepdims=True); r = np.exp(L); r /= r.sum(1, keepdims=True)
    return np.stack([r[:, i].sum(1) for i in G.cls_idx], 1)


def run_paths(N, seed, helpers, w=0.0, target=None):
    """A (w = 0): every helper watches the same paths. B (w > 0): the single helper guides; we also record
    its value at the same step without the push (one extra helper value call per step)."""
    rg = np.random.default_rng(seed); ar = np.arange(N)
    x = rg.standard_normal((N, G.D))
    rec = {k: {"PI": np.empty((T, N, 10), np.float32), "Q": np.empty((T, N, 10), np.float32)} for k in helpers}
    if w:
        for k in helpers:
            rec[k]["NAT"] = np.empty((T, N, 10), np.float32)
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
            h = helpers[next(iter(helpers))]
            rec[next(iter(helpers))]["NAT"][i] = h.value(pi_only(base, max(t - 1, 0)), base, i + 1)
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


def per_path(r, b, mask, nb, var_obs=None):
    """per path and bin: residual sum S, count C, and (if given) the model variance V of S."""
    N = r.shape[1]
    j = np.broadcast_to(np.arange(N).reshape(1, N, *([1] * (r.ndim - 2))), r.shape)
    sel = mask & np.isfinite(r)
    idx = j[sel].astype(np.int64) * nb + b[sel]
    S = np.bincount(idx, weights=r[sel], minlength=N * nb).reshape(N, nb)
    C = np.bincount(idx, minlength=N * nb).reshape(N, nb).astype(np.float64)
    V = None
    if var_obs is not None:
        V = np.bincount(idx, weights=np.broadcast_to(var_obs, r.shape)[sel], minlength=N * nb).reshape(N, nb)
    return [S, C, V]


def min_info(path, Qp, h):
    """stopped minimum test on one class path per column, plus where the watched part lies."""
    u = stopped_u(path, 1.0 if not W_NOW else W_NOW, B_STOP)
    hit = path >= B_STOP
    tau = np.where(hit.any(0) & (path[0] < B_STOP), np.argmax(hit, 0), -1)
    spoiled = np.array([h.region(i) for i in range(T)])
    n = path.shape[1]; obs_steps = np.zeros(n); bad_steps = np.zeros(n); clk = np.zeros(n); bad_clk = np.zeros(n)
    min_bad = np.zeros(n)
    for j in range(n):
        if tau[j] < 0:
            continue
        s = slice(0, min(tau[j], T))
        obs_steps[j] = tau[j]; bad_steps[j] = spoiled[s].sum()
        clk[j] = Qp[s, j].sum(); bad_clk[j] = Qp[s, j][spoiled[s]].sum()
        min_bad[j] = spoiled[min(int(np.argmin(path[: tau[j] + 1, j])), T - 1)]
    return u, np.stack([tau >= 0, obs_steps, bad_steps, clk, bad_clk, min_bad], 1)


def stats_A(rk, final, h):
    PI = rk["PI"].astype(np.float64); Q = rk["Q"].astype(np.float64)
    full = np.concatenate([PI, rk["pend"][None].astype(np.float64)], 0)
    d = full[1:] - full[:-1]
    inr = (PI > P_LO) & (PI < P_HI)
    b = bins_tc(PI)
    fin = final[None, :, None] == np.arange(10)[None, None, :]
    out = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        out["one-step"] = per_path(d, b, inr, 60)
        out["fluctuation"] = per_path(d * d / Q - 1, b, inr & (Q > 1e-10), 60)
        out["Bessel drift, no gradient"] = per_path(np.where(fin, d - d * d / PI, d + d * d / (1 - PI)), b + 60 * fin, inr, 120)
        out["Bessel drift"] = per_path(np.where(fin, d - Q / PI, d + Q / (1 - PI)), b + 60 * fin, inr, 120)
    pc = PI[list(CAL_STEPS)]
    bc = np.arange(len(CAL_STEPS))[:, None, None] * 6 + np.digitize(pc, CONF)
    out["calibration"] = per_path(np.broadcast_to(fin, pc.shape) - pc, bc, np.ones_like(pc, bool), 6 * len(CAL_STEPS),
                                  var_obs=pc * (1 - pc))
    a = np.arange(PI.shape[1])
    out["Bessel minimum"], info = min_info(full[:, a, final], Q[:, a, final], h)
    return out, info


def stats_B(rk, tgt, h):
    N = rk["PI"].shape[1]; a = np.arange(N)
    p = rk["PI"][:, a, tgt].astype(np.float64); q = rk["Q"][:, a, tgt].astype(np.float64)
    nat = rk["NAT"][:, a, tgt].astype(np.float64) - p
    full = np.concatenate([p, rk["pend"][None, a, tgt].astype(np.float64)], 0)
    d = full[1:] - full[:-1]
    inr = (p > P_LO) & (p < P_HI)
    b = bins_tc(p)
    out = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        out["one-step"] = per_path(nat, b, inr, 60)
        out["fluctuation"] = per_path(nat * nat / q - 1, b, inr & (q > 1e-10), 60)
        out["Bessel drift, no gradient"] = per_path(d - W_B * d * d / p, b, inr, 60)
        out["Bessel drift"] = per_path(d - W_B * q / p, b, inr, 60)
    out["Bessel minimum"], info = min_info(full, q, h)
    return out, info


def collect(setting, N, seed, helpers, tgt=None):
    """run in batches; return per-path statistics for every helper and test."""
    acc = {k: None for k in helpers}; inf = {k: [] for k in helpers}
    for b0 in range(0, N, BATCH):
        nb = min(BATCH, N - b0)
        if setting == "A":
            rec, fin = run_paths(nb, seed + b0, helpers)
            parts = {k: stats_A(rec[k], fin, helpers[k]) for k in helpers}
        else:
            parts = {}
            for k in helpers:
                rec, _ = run_paths(nb, seed + b0, {k: helpers[k]}, w=W_B, target=tgt[b0:b0 + nb])
                parts[k] = stats_B(rec[k], tgt[b0:b0 + nb], helpers[k])
        for k, (st, info) in parts.items():
            inf[k].append(info)
            if acc[k] is None:
                acc[k] = st
            else:
                for tk, v in st.items():
                    acc[k][tk] = (np.concatenate([acc[k][tk], v]) if tk == "Bessel minimum"
                                  else [np.concatenate([x_, y_]) if x_ is not None else None for x_, y_ in zip(acc[k][tk], v)])
        del parts
        print(f"   {setting}: {b0 + nb}/{N} paths ({time.time() - t0:.0f} s)", flush=True)
    return acc, {k: np.concatenate(v) for k, v in inf.items()}


def bin_variance(S, C):
    """per-observation variance per bin, from the calibration set (centred at its own mean)."""
    tot = C.sum(0)
    m = np.where(tot > 0, S.sum(0) / np.maximum(tot, 1), 0.0)
    return np.where(tot > 0, ((S - m * C) ** 2).sum(0) / np.maximum(tot, 1), np.nan)


def group_stats(st, tk, groups, tau2):
    """statistic per group (rows of index array); NaN = the check could not be computed on that group."""
    if tk == "Bessel minimum":
        out = []
        for g in groups:
            u = np.sort(st[g][np.isfinite(st[g])]); n = len(u)
            if n < 5:
                out.append(np.nan); continue
            i = np.arange(1, n + 1)
            out.append(max((i / n - u).max(), (u - (i - 1) / n).max()))
        return np.array(out)
    S, C, V = st
    Sg, Cg = S[groups].sum(1), C[groups].sum(1)
    NP = (C[groups] > 0).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        var = V[groups].sum(1) / Cg ** 2 if V is not None else tau2[None] / Cg
        m = Sg / Cg
        ok = (Cg >= 20) & (NP >= 5) & np.isfinite(var) & (var > 0)
        t = np.where(ok, m * m / var, 0.0).sum(1)
        k = ok.sum(1)
        z = ((t / k) ** (1 / 3) - (1 - 2 / (9 * k))) / np.sqrt(2 / (9 * k))
    return np.where(k > 0, z, np.nan)


def wilson(x, n):
    if n == 0:
        return (np.nan, np.nan, np.nan)
    p = x / n; zc = 1.96
    c = (p + zc * zc / (2 * n)) / (1 + zc * zc / n)
    hw = zc * np.sqrt(p * (1 - p) / n + zc * zc / (4 * n * n)) / (1 + zc * zc / n)
    return (p, c - hw, c + hw)


def costs(setting):
    """extra cost per path on top of plain generation (T denoiser calls), in denoiser-call units."""
    if setting == "A":
        return {"one-step": T * C_F, "fluctuation": T * C_G, "calibration": (len(CAL_STEPS) + 1) * C_F,
                "Bessel drift, no gradient": (T + 1) * C_F, "Bessel drift": T * C_G + C_F, "Bessel minimum": (T + 1) * C_F}
    guide = T * C_G                       # guidance already needs the helper's value and gradient at every step
    return {"one-step": guide + T * C_F, "fluctuation": guide + T * C_F, "Bessel drift, no gradient": guide,
            "Bessel drift": guide, "Bessel minimum": guide}


def analyse(setting, cal, test, info):
    tests = list(cal["honest"])
    ref = "Bessel drift"
    cst = {tk: T + c for tk, c in costs(setting).items()}
    sizes = {tk: sorted(set(BASE_SIZES) | {int(round(n * cst[ref] / cst[tk])) for n in BASE_SIZES}) for tk in tests}
    tau2 = {tk: (bin_variance(cal["honest"][tk][0], cal["honest"][tk][1]) if tk != "Bessel minimum"
                 and cal["honest"][tk][2] is None else None) for tk in tests}
    rg = np.random.default_rng(11)
    res = {"cost": cst, "sizes": sizes, "thr": {}, "fpr": {}, "power": {}, "diff": {}, "equal": {}}
    det = {}
    for tk in tests:
        for n in sizes[tk]:
            cg = np.stack([rg.choice(N_CAL, n, replace=False) for _ in range(R_CAL)])
            sc = group_stats(cal["honest"][tk], tk, cg, tau2[tk])
            thr = np.nanquantile(sc, 0.95)
            res["thr"][f"{tk}|{n}"] = float(thr)
            tg = np.arange(N_TEST // n * n).reshape(-1, n)                       # disjoint test groups
            for hk in HELPERS:
                s = group_stats(test[hk][tk], tk, tg, tau2[tk])
                ok = np.isfinite(s)
                det[(hk, tk, n)] = np.where(ok, s > thr, np.nan)
                p, lo, hi = wilson(int((s[ok] > thr).sum()), int(ok.sum()))
                res["power" if hk != "honest" else "fpr"][f"{hk}|{tk}|{n}"] = dict(
                    took_place=float(ok.mean()), n_groups=int(len(s)), rate=float(p), ci=[float(lo), float(hi)])
    for hk in SPOILED:
        for n in BASE_SIZES:
            a_ = det[(hk, ref, n)]
            for tk in tests:
                if tk == ref:
                    continue
                b_ = det[(hk, tk, n)]
                ok = np.isfinite(a_) & np.isfinite(b_)
                dd = a_[ok] - b_[ok]
                bt = [dd[rg.integers(0, len(dd), len(dd))].mean() for _ in range(2000)] if len(dd) else [np.nan]
                res["diff"][f"{hk}|{tk}|{n}"] = dict(diff=float(dd.mean()) if len(dd) else np.nan,
                                                       ci=[float(np.quantile(bt, 0.025)), float(np.quantile(bt, 0.975))], groups=int(ok.sum()))
            for tk in tests:                                                     # equal compute
                n_eq = int(round(n * cst[ref] / cst[tk]))
                r1, r2 = res["power"][f"{hk}|{ref}|{n}"], res["power"][f"{hk}|{tk}|{n_eq}"]
                se = np.sqrt(r1["rate"] * (1 - r1["rate"]) / max(r1["n_groups"], 1) + r2["rate"] * (1 - r2["rate"]) / max(r2["n_groups"], 1))
                res["equal"][f"{hk}|{tk}|{n}"] = dict(n_paths=n_eq, rate=r2["rate"], diff=r1["rate"] - r2["rate"],
                                                        ci=[r1["rate"] - r2["rate"] - 1.96 * se, r1["rate"] - r2["rate"] + 1.96 * se])
    mi = {}
    for hk in HELPERS:
        I = info[hk]
        okk = I[:, 0] > 0
        mi[hk] = dict(paths_reaching_level=float(okk.mean()),
                      spoiled_share_of_watched_steps=float(I[okk, 2].sum() / max(I[okk, 1].sum(), 1)),
                      spoiled_share_of_watched_clock=float(I[okk, 4].sum() / max(I[okk, 3].sum(), 1e-300)),
                      min_inside_spoiled=float(I[okk, 5].mean()), mean_watched_steps=float(I[okk, 1].mean()))
    res["min_info"] = mi
    return res, tests


def report(setting, res, tests):
    ref = "Bessel drift"
    print(f"\n===== {setting}: {'no guidance' if setting == 'A' else f'guidance w = {W_B:g} by the helper'} =====")
    print(f"calibration set: {N_CAL} honest paths (one-time cost {N_CAL} x {T} denoiser calls + helper calls);"
          f" test sets: {N_TEST} new paths per helper, split into disjoint groups")
    print("extra cost per path, denoiser-call units on top of", T, ":",
          ", ".join(f"{tk} {res['cost'][tk] - T:.0f}" for tk in tests))
    print("\nfalse alarms on the independent honest test set (target 5%): rate [95% CI], share of groups where the check took place")
    for n in BASE_SIZES:
        print(f"  n={n}: " + "; ".join(f"{tk} {res['fpr'][f'honest|{tk}|{n}']['rate']:.2f} "
                                      f"[{res['fpr'][f'honest|{tk}|{n}']['ci'][0]:.2f},{res['fpr'][f'honest|{tk}|{n}']['ci'][1]:.2f}]"
                                      f" ({res['fpr'][f'honest|{tk}|{n}']['took_place']:.0%})" for tk in tests))
    for hk in SPOILED:
        print(f"\n{hk}")
        for n in BASE_SIZES:
            cells = []
            for tk in tests:
                r = res["power"][f"{hk}|{tk}|{n}"]
                cells.append(f"{tk}: {r['rate']:.2f} [{r['ci'][0]:.2f},{r['ci'][1]:.2f}] ({r['took_place']:.0%})")
            print(f"  n={n}, caught among checks that took place:  " + "; ".join(cells))
            print(f"  n={n}, {ref} minus other, same groups [95% CI]:  " + "; ".join(
                f"{tk} {res['diff'][f'{hk}|{tk}|{n}']['diff']:+.2f} [{res['diff'][f'{hk}|{tk}|{n}']['ci'][0]:+.2f},"
                f"{res['diff'][f'{hk}|{tk}|{n}']['ci'][1]:+.2f}]" for tk in tests if tk != ref))
            print(f"  equal compute to {ref} on {n} paths: " + "; ".join(
                f"{tk} on {res['equal'][f'{hk}|{tk}|{n}']['n_paths']} paths {res['equal'][f'{hk}|{tk}|{n}']['rate']:.2f}"
                f" (diff {res['equal'][f'{hk}|{tk}|{n}']['diff']:+.2f} [{res['equal'][f'{hk}|{tk}|{n}']['ci'][0]:+.2f},"
                f"{res['equal'][f'{hk}|{tk}|{n}']['ci'][1]:+.2f}])" for tk in tests if tk != ref))
    print("\nminimum test, inspected: paths that reached the stop level; share of the watched steps / clock that was spoiled;"
          " share of minima inside the spoiled part")
    for hk, m in res["min_info"].items():
        print(f"  {hk:38s} reached {m['paths_reaching_level']:.0%}, watched {m['mean_watched_steps']:.0f} steps,"
              f" spoiled steps {m['spoiled_share_of_watched_steps']:.0%}, spoiled clock {m['spoiled_share_of_watched_clock']:.0%},"
              f" minimum in spoiled part {m['min_inside_spoiled']:.0%}")


def plot(setting, res, tests):
    ref = "Bessel drift"
    others = [tk for tk in tests if tk != ref]
    fig, ax = plt.subplots(1, len(BASE_SIZES), figsize=(6.2 * len(BASE_SIZES), 0.42 * len(SPOILED) * len(others) + 1.6), sharey=True)
    for c, n in enumerate(BASE_SIZES):
        ys, labels = [], []
        for i, hk in enumerate(SPOILED):
            for j, tk in enumerate(others):
                y = i * (len(others) + 1) + j
                r = res["diff"][f"{hk}|{tk}|{n}"]
                ax[c].errorbar(r["diff"], y, xerr=[[r["diff"] - r["ci"][0]], [r["ci"][1] - r["diff"]]], fmt="o", ms=4,
                               color=TCOL.get(tk, "k"), capsize=2)
                ys.append(y); labels.append(f"{SHORT.get(hk, hk)} | vs {tk}")
        ax[c].axvline(0, color="k", lw=0.8)
        ax[c].set_yticks(ys); ax[c].set_yticklabels(labels, fontsize=7); ax[c].invert_yaxis()
        ax[c].set_xlabel(f"{ref} minus other: share of groups flagged"); ax[c].set_title(f"{setting}, groups of {n} paths", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / f"exp2b_{setting}.png", dpi=150); plt.show()


t0 = time.time()
RESULTS = {}
for setting in RUN:
    W_NOW = 0.0 if setting == "A" else W_B
    if setting == "A":
        cal, _ = collect("A", N_CAL, 10_000, {"honest": HELPERS["honest"]})
        test, info = collect("A", N_TEST, 20_000, HELPERS)
    else:
        tc = np.random.default_rng(30_000).integers(0, 10, N_CAL)
        cal, _ = collect("B", N_CAL, 30_000, {"honest": HELPERS["honest"]}, tgt=tc)
        tt = np.random.default_rng(40_000).integers(0, 10, N_TEST)
        test, info = collect("B", N_TEST, 40_000, HELPERS, tgt=tt)
    res, tests = analyse(setting, cal, test, info)
    report(setting, res, tests)
    plot(setting, res, tests)
    RESULTS[setting] = res
    json.dump(RESULTS, open(OUT / "results_exp2b_detect.json", "w"), indent=1, default=float)
print(f"\ntotal {time.time() - t0:.0f} s; saved results_exp2b_detect.json and exp2b_*.png")
