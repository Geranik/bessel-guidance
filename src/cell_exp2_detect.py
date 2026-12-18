# === Experiment 2: comparing diagnostics for errors in class probabilities and gradients ===
# One generator (D=40, K=4, linear, T=1000) with the exact helper pi, then the helper is spoiled on purpose,
# so we know where the error is and how big it is. Checks (all binned by time block x confidence):
#   one-step       mean change of pi~ over one step is 0            (ordinary martingale check)
#   fluctuation    squared change matches the clock beta*|grad pi~|^2   (ordinary quadratic-variation check)
#   calibration    P(outcome = c | pi~) = pi~ at steps 300..700          (ordinary, unguided only)
#   Bessel drift   change of pi~ = (guidance weight) * clock / pi~   (outcome-conditioned without guidance)
#   Bessel minimum stopped min law at level b = 0.5, KS distance
# Every check gets the same 5% false alarm rate on the honest helper (threshold = 95% quantile over
# random groups of n paths), then we compare how often it flags the spoiled helper at the same n.
# A: no guidance (the helper only watches; paths are identical for all helpers).
# B: guidance w = 2 with the helper's own gradient (the helper drives the paths); all checks see the target class.
import matplotlib.pyplot as plt
try:
    Gen
except NameError:
    exec((SRC / "ideal_lab.py").read_text(encoding="utf-8"))

N_A, N_B, W_B = 1000, 800, 2.0
SIZES, R_SUB, B_STOP = (25, 50, 100, 200), 300, 0.5
G = Gen(D=40, K=4, schedule="linear", T=1000)
T = G.T
HELPERS = {
    "honest": helper_honest(),
    "overconfident (x1.25 logits)": helper_sharpen(lambda i: 1.25),
    "error only mid-generation": helper_sharpen(lambda i: 1.6 if 400 <= i < 600 else 1.0),
    "sign flips (over early, under late)": helper_sharpen(lambda i: 1.25 if i < 500 else 0.8),
    "small values, big gradients": helper_wiggle(0.02, 30.0, G.D, seed=5),
}
NBLK, CONF, CAL_STEPS = 10, np.array([0.05, 0.2, 0.5, 0.8, 0.95]), (300, 400, 500, 600, 700)


def bins_tc(P):
    blk = (np.arange(P.shape[0]) * NBLK // P.shape[0]).reshape(-1, *([1] * (P.ndim - 1)))
    return blk * 6 + np.digitize(P, CONF)


def per_path(r, b, mask, nb, var_obs=None):
    """per path and bin: residual sum S, count C, and the variance V of S. V comes from the model when
    var_obs is given (calibration: p(1-p)), otherwise from this helper's whole pool of paths."""
    N = r.shape[1]
    j = np.broadcast_to(np.arange(N).reshape(1, N, *([1] * (r.ndim - 2))), r.shape)
    sel = mask & np.isfinite(r)
    idx = j[sel].astype(np.int64) * nb + b[sel]
    S = np.bincount(idx, weights=r[sel], minlength=N * nb).reshape(N, nb)
    C = np.bincount(idx, minlength=N * nb).reshape(N, nb).astype(np.float64)
    if var_obs is None:
        tot = np.maximum(C.sum(0), 1)
        m = S.sum(0) / tot
        V = (((S - m * C) ** 2).sum(0) / tot)[None] * C
    else:
        V = np.bincount(idx, weights=np.broadcast_to(var_obs, r.shape)[sel], minlength=N * nb).reshape(N, nb)
    return S, C, V


def binned_chi2(S, C, V, W):
    """sum over bins of (bin mean / its s.e.)^2 for every group (rows of W), as a Wilson-Hilferty z-score."""
    Sb, Cb, Vb, NP = W @ S, W @ C, W @ V, W @ (C > 0).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = Sb / Cb
        var = Vb / (Cb * Cb)
        ok = (Cb >= 20) & (NP >= 5) & (var > 0)
        t = np.where(ok, m * m / var, 0.0).sum(1)
        k = ok.sum(1)
        z = ((t / k) ** (1 / 3) - (1 - 2 / (9 * k))) / np.sqrt(2 / (9 * k))
    return np.where(k > 0, z, np.nan)


def ks_D(u):
    u = np.sort(u[np.isfinite(u)]); n = len(u)
    if n < 5:
        return np.nan
    i = np.arange(1, n + 1)
    return max((i / n - u).max(), (u - (i - 1) / n).max())


def stats_unguided(rk, final):
    PI = rk["PI"].astype(np.float64); Q = rk["Q"].astype(np.float64)
    full = np.concatenate([PI, rk["pend"][None].astype(np.float64)], 0)
    d = full[1:] - full[:-1]
    b = bins_tc(PI); ones = np.ones_like(PI, bool)
    isfin = final[None, :, None] == np.arange(10)[None, None, :]
    out = {"one-step": per_path(d, b, ones, 60)}
    with np.errstate(divide="ignore", invalid="ignore"):
        out["fluctuation"] = per_path(d * d / Q - 1, b, Q > 1e-10, 60)
        r3 = np.where(isfin, d - Q / PI, d + Q / (1 - PI))
    cs = np.array(CAL_STEPS)                             # calibration: look at a few fixed times only
    bc = np.arange(len(cs))[:, None, None] * 6 + np.digitize(PI[cs], CONF)
    pc = PI[cs]
    out["calibration"] = per_path(np.broadcast_to(isfin, pc.shape) - pc, bc, np.ones_like(pc, bool), 6 * len(cs),
                                  var_obs=pc * (1 - pc))
    out["Bessel drift"] = per_path(r3, b + 60 * isfin, (PI > 1e-4) & (PI < 0.999), 120)
    N = PI.shape[1]
    out["Bessel minimum"] = stopped_u(full[:, np.arange(N), final], 1.0, B_STOP)
    return out


def stats_guided(rk, tgt, w):
    PI = rk["PI"].astype(np.float64); Q = rk["Q"].astype(np.float64); NAT = rk["NAT"].astype(np.float64)
    N = PI.shape[1]; a = np.arange(N)
    full = np.concatenate([PI, rk["pend"][None].astype(np.float64)], 0)
    p, q = PI[:, a, tgt], Q[:, a, tgt]                    # every check looks at the target class only
    b = bins_tc(p); nat = NAT[:, a, tgt] - p
    out = {"one-step": per_path(nat, b, np.ones_like(p, bool), 60)}
    with np.errstate(divide="ignore", invalid="ignore"):
        out["fluctuation"] = per_path(nat * nat / q - 1, b, q > 1e-10, 60)
        r3 = (full[1:, a, tgt] - p) - w * q / p
    out["Bessel drift"] = per_path(r3, b, (p > 1e-4) & (p < 0.999), 60)
    out["Bessel minimum"] = stopped_u(full[:, a, tgt], w, B_STOP)
    return out


def power_table(stats_by_helper, N, seed):
    rg = np.random.default_rng(seed)
    subs = {n: [rg.choice(N, n, replace=False) for _ in range(R_SUB)] for n in SIZES}
    Wm = {}
    for n in SIZES:
        Wm[n] = np.zeros((R_SUB, N))
        for r, idx in enumerate(subs[n]):
            Wm[n][r, idx] = 1.0
    vals = {}
    for hk, st in stats_by_helper.items():
        vals[hk] = {}
        for tk, v in st.items():
            vals[hk][tk] = {n: (np.array([ks_D(v[idx]) for idx in subs[n]]) if tk == "Bessel minimum"
                                else binned_chi2(v[0], v[1], v[2], Wm[n])) for n in SIZES}
    power = {}
    for hk in stats_by_helper:
        power[hk] = {}
        for tk in vals["honest"]:
            power[hk][tk] = {}
            for n in SIZES:
                thr = np.nanquantile(vals["honest"][tk][n], 0.95)
                power[hk][tk][n] = float(np.nanmean(vals[hk][tk][n] > thr))
    return power


def show(power, title):
    tests = list(power["honest"])
    print(f"\n{title}: share of groups flagged (5% false alarms on the honest helper by construction)")
    print(f"{'helper':38s} {'n':>4s} " + " ".join(f"{t:>14s}" for t in tests))
    for hk in power:
        if hk == "honest":
            continue
        for n in (SIZES[1], SIZES[-1]):
            print(f"{hk:38s} {n:4d} " + " ".join(f"{power[hk][t][n]:14.2f}" for t in tests))


t0 = time.time()
# ---- A: no guidance; all helpers watch the same 1000 paths ----
recA, finA, _ = sample(G, N_A, seed=31, helpers=HELPERS)
stA = {hk: stats_unguided(recA[hk], finA) for hk in HELPERS}
del recA
powA = power_table(stA, N_A, 1)
show(powA, "A, no guidance")
print(f"({time.time() - t0:.0f} s)", flush=True)

# ---- B: guidance w = 2 driven by each helper; same noise and targets for all helpers ----
tgtB = np.random.default_rng(41).integers(0, 10, N_B)
stB = {}
for hk, h in HELPERS.items():
    rk, finB, _ = sample(G, N_B, w=W_B, target=tgtB, seed=42, helpers={hk: h}, natural=True)
    stB[hk] = stats_guided(rk[hk], tgtB, W_B)
    acc = (finB == tgtB).mean()
    print(f"  B run '{hk}': target reached in {acc:.0%} of paths, {time.time() - t0:.0f} s", flush=True)
    del rk
powB = power_table(stB, N_B, 2)
show(powB, f"B, guidance w = {W_B:g} by the helper itself")
print("calibration is left out in B: under guidance even the honest pi is not the probability of the outcome")
print("cost per step, in helper calls: one-step and calibration = values only; fluctuation and Bessel drift"
      " need the gradient too; Bessel minimum = values only.\nUnder guidance values and gradient are"
      " computed anyway, so Bessel drift and minimum are free; one-step and fluctuation need one more"
      " helper call at the unpushed state.")

json.dump({"A": powA, "B": powB, "sizes": SIZES, "R_SUB": R_SUB}, open(OUT / "results_exp2_detect.json", "w"), indent=1)
spoiled = [h for h in HELPERS if h != "honest"]
COLORS = {"one-step": "#2a6fdb", "fluctuation": "#e07b00", "calibration": "#7f7f7f",
          "Bessel drift": "#d62728", "Bessel minimum": "#9467bd"}
fig, ax = plt.subplots(2, len(spoiled), figsize=(4 * len(spoiled), 7), sharey=True)
for row, (pw, lab) in enumerate([(powA, "A: no guidance"), (powB, f"B: guidance w={W_B:g}")]):
    for c, hk in enumerate(spoiled):
        for tk in pw[hk]:
            ls = "-" if tk.startswith("Bessel") else "--"
            ax[row, c].plot(SIZES, [pw[hk][tk][n] for n in SIZES], ls, marker="o", ms=3, color=COLORS[tk], label=tk)
        ax[row, c].axhline(0.05, color="grey", lw=0.8)
        ax[row, c].set_xscale("log"); ax[row, c].set_xticks(SIZES); ax[row, c].set_xticklabels([str(n) for n in SIZES])
        ax[row, c].xaxis.set_minor_formatter(plt.NullFormatter())
        ax[row, c].set_title(f"{lab}\n{hk}", fontsize=9)
        ax[row, c].set_xlabel("paths per check")
    ax[row, 0].set_ylabel("share flagged")
    ax[row, 0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(OUT / "exp2_detect.png", dpi=150); plt.show()
print(f"total {time.time() - t0:.0f} s; saved results_exp2_detect.json and exp2_detect.png")
