# === Experiment 1b: why does the dip formula miss, and on which grids does it hold? ===
# One continuous process (D=40, K=4; linear VP SDE, beta from 0.1 to 20; noise levels s from 1e-3 to 1)
# discretised on several grids. The first and the last noise level are the same on every grid,
# so only the step changes. Three predictions side by side, none fitted to these runs:
#   plain    Bessel formula P(dip | x) = (s(b) - s(x)) / (s(b) - s(m))
#   grid     the same with both levels moved outwards by 0.583*sqrt(clock step near the level) (a hypothesis)
#   learned  dip frequency by start value, learned on an independent run with T = 1000
# Intervals: bootstrap over whole paths (a path keeps all its classes). Paths that reach neither level
# before the end are counted, not dropped: the observed share is then an interval (as no dip ... as dip).
# Diagnostic (not a prediction): the same formula with the mean pi at the moments the levels were actually
# seen; for a martingale pi this is exact on any grid, so it tells whether the miss is overshoot or dynamics.
# Local check: under BES(2w+1) the mean step of pi equals w_eff * mean(step^2) / pi, so
# kappa = sum(dpi) / sum(dpi^2 / pi) should equal w_eff in every band of pi (0, 1 or 2 here).
import matplotlib.pyplot as plt
try:
    Gen
except NameError:
    exec((SRC / "ideal_lab.py").read_text(encoding="utf-8"))

A_LEV, B_LEV, M_LEVS, B1 = 0.3, 0.9, (0.1, 0.2), 0.5826
GRIDS, N_PATHS, N_BOOT, EPS, W_G = (250, 500, 1000, 2000, 4000), 1000, 1000, 1e-3, 2.0
CASES = (("any class", 0.0), ("given class", 1.0), (f"guided w={W_G:g}", W_G))
XBINS = np.array([A_LEV, 0.33, 0.37, 0.45, 0.6, B_LEV])
KBANDS = np.array([0.1, 0.2, 0.3, 0.45, 0.6, 0.75, 0.9])
COLS = ["started", "dip", "censored", "jumped", "plain", "grid", "learned", "exit", "pend_dip", "pend_up", "up"]


class GridGen(Gen):
    """the same continuous VP SDE on a grid of T noise levels between s = EPS and s = 1."""

    def __init__(self, T):
        super().__init__(D=40, K=4, schedule="linear", T=T)
        s = EPS + (1 - EPS) * np.arange(T) / (T - 1)
        ab = np.exp(-0.1 * s - 0.5 * (20.0 - 0.1) * s ** 2)
        self.abar = ab
        self.alphas = np.concatenate([[ab[0]], ab[1:] / ab[:-1]])
        self.betas = 1 - self.alphas
        self.h = (1 - EPS) / (T - 1)
        self.name = f"T={T}"

    def model_clean(self, x):
        keep = self.abar
        self.abar = np.array([1.0])
        out = self.model(x, 0)
        self.abar = keep
        return out


def run(G, N, seed, w=0.0, target=None, keep_x=False):
    """exact-score DDPM on the grid; returns pi before each step, clock beta*|grad pi|^2,
    exact posterior of the finished (clean) sample, and the states if asked."""
    rg = np.random.default_rng(seed)
    ar = np.arange(N)
    x = rg.standard_normal((N, G.D))
    PI = np.empty((G.T, N, 10), np.float32)
    Q = np.empty((G.T, N, 10), np.float32)
    X = np.empty((G.T, N, G.D), np.float32) if keep_x else None
    score, pi, sc = G.model(x, G.T - 1)
    for i, t in enumerate(range(G.T - 1, -1, -1)):
        g = sc - score[None]
        PI[i] = pi
        Q[i] = (G.betas[t] * ((pi.T[:, :, None] * g) ** 2).sum(2)).T
        if keep_x:
            X[i] = x
        z = rg.standard_normal(x.shape) if t > 0 else 0.0
        xn = (x + G.betas[t] * score) / np.sqrt(G.alphas[t]) + np.sqrt(G.betas[t]) * z
        if w:
            xn = xn + (w * G.betas[t] / np.sqrt(G.alphas[t])) * g[target, ar]
        x = xn
        score, pi, sc = G.model(x, t - 1) if t > 0 else G.model_clean(x)
    return PI, Q, pi.astype(np.float32), X


def dip_events(path, m, a=A_LEV, b=B_LEV):
    """path (S, n). Start = first step with pi >= a. ev: 1 dip (pi <= m before >= b), 0 reached b first,
    -1 neither before the end (censored), -2 never reached a, -3 jumped from below a to >= b in one step.
    Also returns the start step and the exit step (first step at or beyond a level)."""
    S, n = path.shape
    ge = path >= a
    has = ge.any(0)
    ia = np.argmax(ge, 0)
    x = path[ia, np.arange(n)]
    after = np.arange(S)[:, None] >= ia[None]
    hb, hm = (path >= b) & after, (path <= m) & after
    tb = np.where(hb.any(0), np.argmax(hb, 0), S + 1)
    tm = np.where(hm.any(0), np.argmax(hm, 0), S + 1)
    ev = np.where(tm < tb, 1, np.where(tb < tm, 0, -1))
    ev = np.where(x >= b, -3, ev)
    return x, np.where(has, ev, -2), ia, np.minimum(np.minimum(tb, tm), S - 1)


def p_bessel(x, m, w, b=B_LEV):
    with np.errstate(divide="ignore", invalid="ignore"):
        return (s_fun(b, w) - s_fun(x, w)) / (s_fun(b, w) - s_fun(m, w))


def grid_shift(P, Q, y, half=0.03):
    sel = np.abs(P - y) < half
    return B1 * np.sqrt(Q[sel]).mean() if sel.any() else 0.0


def columns(PI, Q, pend, wc, target=None):
    """one column per tracked (path, class): pi path, clock, weight, path id."""
    N = PI.shape[1]
    full = np.concatenate([PI, pend[None]], 0)
    if target is not None:
        a = np.arange(N)
        return full[:, a, target].astype(np.float64), Q[:, a, target].astype(np.float64), np.ones(N), a
    w = np.ones(N * 10) if wc == 0.0 else pend.reshape(-1).astype(np.float64)
    return (full.reshape(full.shape[0], -1).astype(np.float64), Q.reshape(Q.shape[0], -1).astype(np.float64),
            w, np.repeat(np.arange(N), 10))


def learn(path, w, m):
    x, ev, _, _ = dip_events(path, m)
    dec = ev >= 0
    xb = np.clip(np.digitize(x, XBINS) - 1, 0, len(XBINS) - 2)
    fr = np.array([(w * (ev == 1))[dec & (xb == j)].sum() / w[dec & (xb == j)].sum()
                   if (dec & (xb == j)).sum() >= 20 else np.nan for j in range(len(XBINS) - 1)])
    return np.where(np.isnan(fr), np.nanmean(fr), fr), float((w * (ev == -1)).sum() / (w * (ev >= -1)).sum())


def path_sums(path, q, w, pid, N, m, wc, rule):
    """per path: weighted counts (started, dip, censored, jumped), the three predictions, and a diagnostic:
    the same formula with the mean values of pi at the moments the levels were actually seen (exit)."""
    x, ev, _, te = dip_events(path, m)
    st, dip, up = ev >= -1, ev == 1, ev == 0
    cm, cb = grid_shift(path[:-1], q, m), grid_shift(path[:-1], q, B_LEV)
    v = path[te, np.arange(path.shape[1])]                       # pi where the level was first seen
    L = (w * dip * v).sum() / (w * dip).sum()
    U = (w * up * v).sum() / (w * up).sum()
    xb = np.clip(np.digitize(x, XBINS) - 1, 0, len(XBINS) - 2)
    preds = [np.where(st, p_bessel(x, m, wc), 0.0), np.where(st, p_bessel(x, m - cm, wc, b=B_LEV + cb), 0.0),
             np.where(st, rule[xb], 0.0), np.where(st, p_bessel(x, L, wc, b=U), 0.0)]
    pe = path[-1]
    cols = np.stack([st, dip, ev == -1, ev == -3] + preds + [dip * pe, up * pe, up], 1) * w[:, None]
    out = np.zeros((N, len(COLS)))
    np.add.at(out, pid, cols)
    return out, (cm, cb, L, U)


def kappa_sums(path, w, pid, N):
    """per path and band of pi: sum of w*dpi and of w*dpi^2/pi (local drift-to-variance check)."""
    nb = len(KBANDS) - 1
    A, B = np.zeros(N * nb), np.zeros(N * nb)
    S = path.shape[0] - 1
    for s0 in range(0, S, 500):                                  # in chunks, to keep memory small
        s1 = min(s0 + 500, S)
        P = path[s0:s1]
        d = path[s0 + 1:s1 + 1] - P
        band = np.digitize(P, KBANDS) - 1
        ok = (band >= 0) & (band < nb)
        idx = np.broadcast_to(pid[None, :], P.shape)[ok] * nb + band[ok]
        ww = np.broadcast_to(w[None, :], P.shape)[ok]
        A += np.bincount(idx, weights=ww * d[ok], minlength=N * nb)
        B += np.bincount(idx, weights=ww * d[ok] ** 2 / P[ok], minlength=N * nb)
    return A.reshape(N, nb), B.reshape(N, nb)


def boot_rows(arr, rg, B=N_BOOT):
    N = len(arr)
    return np.stack([arr[rg.integers(0, N, N)].sum(0) for _ in range(B)])


t0 = time.time()
SIM, SHIFT, RULE = {}, {}, {}
# ---- the learned rule: independent runs at T = 1000 ----
Gtr = GridGen(1000)
PI, Q, pend, _ = run(Gtr, N_PATHS, seed=4242)
for cname, wc in CASES[:2]:
    path, q, w, pid = columns(PI, Q, pend, wc)
    for m in M_LEVS:
        RULE[(cname, m)] = learn(path, w, m)
tgt = np.random.default_rng(4343).integers(0, 10, N_PATHS)
PI, Q, pend, _ = run(Gtr, N_PATHS, seed=4444, w=W_G, target=tgt)
path, q, w, pid = columns(PI, Q, pend, W_G, tgt)
for m in M_LEVS:
    RULE[(CASES[2][0], m)] = learn(path, w, m)
print(f"learned rule ready ({time.time() - t0:.0f} s)", flush=True)

# ---- the same process on every grid ----
for T in GRIDS:
    G = GridGen(T)
    PI, Q, pend, _ = run(G, N_PATHS, seed=100 + T)
    for cname, wc in CASES[:2]:
        path, q, w, pid = columns(PI, Q, pend, wc)
        for m in M_LEVS:
            SIM[(T, cname, m)], SHIFT[(T, cname, m)] = path_sums(path, q, w, pid, N_PATHS, m, wc, RULE[(cname, m)][0])
        SIM[(T, cname, "kappa")] = kappa_sums(path, w, pid, N_PATHS)
        del path, q
    tgt = np.random.default_rng(200 + T).integers(0, 10, N_PATHS)
    PI, Q, pend, _ = run(G, N_PATHS, seed=300 + T, w=W_G, target=tgt)
    cname = CASES[2][0]
    path, q, w, pid = columns(PI, Q, pend, W_G, tgt)
    for m in M_LEVS:
        SIM[(T, cname, m)], SHIFT[(T, cname, m)] = path_sums(path, q, w, pid, N_PATHS, m, W_G, RULE[(cname, m)][0])
    SIM[(T, cname, "kappa")] = kappa_sums(path, w, pid, N_PATHS)
    del PI, Q, path, q
    print(f"grid T={T} done ({time.time() - t0:.0f} s)", flush=True)

# ---- table: prediction - observation - interval - unfinished paths ----
rg = np.random.default_rng(0)
RES = []
for cname, wc in CASES:
    for m in M_LEVS:
        for T in GRIDS:
            arr = SIM[(T, cname, m)]
            tot, bt = arr.sum(0), boot_rows(arr, rg)
            low, high = tot[1] / tot[0], (tot[1] + tot[2]) / tot[0]
            blow, bhigh = bt[:, 1] / bt[:, 0], (bt[:, 1] + bt[:, 2]) / bt[:, 0]
            r = dict(case=cname, w_eff=wc, m=m, T=T, h=(1 - EPS) / (T - 1), low=low, high=high,
                     obs_ci=(np.quantile(blow, 0.025), np.quantile(bhigh, 0.975)),
                     censored=tot[2] / tot[0], jumped=tot[3] / (tot[0] + tot[3]))
            cm, cb, L, U = SHIFT[(T, cname, m)]
            r.update(L=L, U=U, c_m=cm, c_b=cb, pend_dip=tot[8] / tot[1], pend_up=tot[9] / tot[10])
            for k, name in [(4, "plain"), (5, "grid"), (6, "learned"), (7, "exit")]:
                p, bp = tot[k] / tot[0], bt[:, k] / bt[:, 0]
                r[name] = p
                r[name + "_err"] = p - 0.5 * (low + high)
                r[name + "_ci"] = (np.quantile(bp - bhigh, 0.025), np.quantile(bp - blow, 0.975))
            RES.append(r)


def f3(v):
    return f"{v:+.3f}"


print("\nstart at pi = 0.3; dip = pi falls to m before reaching 0.9. err = prediction - observation;"
      " [..] = 95% bootstrap interval over whole paths, censoring included")
for cname, _ in CASES:
    for m in M_LEVS:
        print(f"\n{cname}, m = {m}")
        print(f"{'T':>5s} {'observed':>13s} {'95% interval':>15s} {'unfinished':>10s} {'jumped':>7s}   "
              f"{'plain err':>23s} {'grid err':>23s} {'learned err':>23s} {'exit-level err':>23s}")
        for r in [r for r in RES if r["case"] == cname and r["m"] == m]:
            ob = f"{r['low']:.3f}" if r["high"] - r["low"] < 0.0005 else f"{r['low']:.3f}-{r['high']:.3f}"
            ci = f"[{r['obs_ci'][0]:.3f}, {r['obs_ci'][1]:.3f}]"
            cells = [f"{f3(r[k + '_err'])} [{f3(r[k + '_ci'][0])},{f3(r[k + '_ci'][1])}]" for k in ("plain", "grid", "learned", "exit")]
            print(f"{r['T']:5d} {ob:>13s} {ci:>15s} {100 * r['censored']:9.2f}% {100 * r['jumped']:6.2f}%   "
                  + " ".join(f"{c:>23s}" for c in cells))

print("\nwhere the levels were actually seen (mean pi at the first step at/beyond the level) vs the grid-shift guess,"
      "\nand the optional-stopping check: mean final pi after a dip / after reaching b vs pi at that moment")
for cname, _ in CASES:
    for m in M_LEVS:
        for r in [r for r in RES if r["case"] == cname and r["m"] == m]:
            os_ = (f"; final pi after dip {r['pend_dip']:.3f}, after top {r['pend_up']:.3f}"
                   if cname == "any class" else "")
            print(f"  {cname:14s} m={m} T={r['T']:5d}: dip seen at {r['L']:.3f} (level {m}, guess {m - r['c_m']:.3f}),"
                  f" top seen at {r['U']:.3f} (level {B_LEV}, guess {B_LEV + r['c_b']:.3f}){os_}")

# ---- does the error vanish as the step shrinks? fit err = a + c*sqrt(h) (diagnostic, not a correction) ----
print("\nextrapolation to zero step, err = a + c*sqrt(h), weighted by the bootstrap s.e.:")
FIT = {}
for cname, _ in CASES:
    for m in M_LEVS:
        rr = [r for r in RES if r["case"] == cname and r["m"] == m]
        for k in ("plain", "grid"):
            y = np.array([r[k + "_err"] for r in rr]); sh = np.sqrt([r["h"] for r in rr])
            se = np.array([(r[k + "_ci"][1] - r[k + "_ci"][0]) / 3.92 for r in rr])
            Xd = np.stack([np.ones_like(sh), sh], 1) / se[:, None]
            coef, *_ = np.linalg.lstsq(Xd, y / se, rcond=None)
            cov = np.linalg.inv(Xd.T @ Xd)
            FIT[(cname, m, k)] = (coef[0], np.sqrt(cov[0, 0]), coef[1])
            print(f"  {cname:14s} m={m}  {k:5s}: error at zero step a = {coef[0]:+.3f} ± {2 * np.sqrt(cov[0, 0]):.3f},"
                  f" slope c = {coef[1]:+.2f}")

# ---- local check of the law: kappa should equal w_eff in every band of pi ----
print("\nlocal check: kappa = sum(dpi) / sum(dpi^2/pi) by band of pi (theory: 0 / 1 / 2), 95% interval over paths")
bands = [f"{KBANDS[i]:.2f}-{KBANDS[i + 1]:.2f}" for i in range(len(KBANDS) - 1)]
KAP = {}
for cname, wc in CASES:
    print(f"{cname:14s} T    " + " ".join(f"{b:>18s}" for b in bands))
    for T in GRIDS:
        A, Bm = SIM[(T, cname, "kappa")]
        k = A.sum(0) / Bm.sum(0)
        bt = np.stack([(lambda i: A[i].sum(0) / Bm[i].sum(0))(rg.integers(0, len(A), len(A))) for _ in range(300)])
        lo, hi = np.nanquantile(bt, 0.025, 0), np.nanquantile(bt, 0.975, 0)
        KAP[(cname, T)] = (k, lo, hi)
        print(f"{'':14s} {T:<4d} " + " ".join(f"{k[i]:6.2f} [{lo[i]:5.2f},{hi[i]:5.2f}]" for i in range(len(k))))


# ---- re-runs from the very start states (given class): censored continuations are kept as an interval ----
def continue_batch(G, X0, I0, R, cls, seed):
    n = len(X0)
    rgc = np.random.default_rng(seed)
    x = np.repeat(X0.astype(np.float64), R, 0)
    i0, cl = np.repeat(I0, R), np.repeat(cls, R)
    P = np.full((G.T + 1, n * R), np.nan)
    for i in range(int(I0.min()), G.T):
        t = G.T - 1 - i
        act = np.where(i0 <= i)[0]
        score, pi, sc = G.model(x[act], t)
        P[i, act] = pi[np.arange(len(act)), cl[act]]
        z = rgc.standard_normal((len(act), G.D)) if t > 0 else 0.0
        x[act] = (x[act] + G.betas[t] * score) / np.sqrt(G.alphas[t]) + np.sqrt(G.betas[t]) * z
    _, pi, _ = G.model_clean(x)
    P[G.T] = pi[np.arange(n * R), cl]
    return P


RERUN = {}
for T in (250, 1000):
    G = GridGen(T)
    n_st, R_RE, m = 30, 40, 0.2
    PI, Q, pend, X = run(G, 4 * n_st, seed=700 + T, keep_x=True)
    fin = pend.argmax(1)
    path = np.concatenate([PI, pend[None]], 0).astype(np.float64)[:, np.arange(len(fin)), fin]
    x, ev, ia, _ = dip_events(path, m)
    pick = np.where((ev >= -1) & (ia < G.T))[0][:n_st]            # started states, censored or not
    P = continue_batch(G, X[ia[pick], pick], ia[pick], R_RE, fin[pick], 77).reshape(G.T + 1, len(pick), R_RE)
    cm, cb, _, _ = SHIFT[(T, "given class", m)]
    rows = []
    for j, jj in enumerate(pick):
        sub = P[ia[jj]:, j, :]
        wts = sub[-1]                                               # P(Y = class | continuation)
        _, e2, _, _ = dip_events(sub, m, a=-1.0)
        lo, hi = (wts * (e2 == 1)).sum() / wts.sum(), (wts * (e2 != 0)).sum() / wts.sum()
        rows.append((x[jj], lo, hi, (wts * (e2 == -1)).sum() / wts.sum(), p_bessel(x[jj], m, 1.0),
                     p_bessel(x[jj], m - cm, 1.0, b=B_LEV + cb)))
    rows = np.array(rows)
    mid = 0.5 * (rows[:, 1] + rows[:, 2])
    dif = np.stack([rows[:, 4] - mid, rows[:, 5] - mid], 1)
    bt = np.stack([dif[rg.integers(0, len(dif), len(dif))].mean(0) for _ in range(1000)])
    RERUN[T] = dict(rows=rows.tolist(), plain=dif[:, 0].mean(), grid=dif[:, 1].mean(),
                    ci_plain=np.quantile(bt[:, 0], [0.025, 0.975]).tolist(), ci_grid=np.quantile(bt[:, 1], [0.025, 0.975]).tolist(),
                    censored=float(rows[:, 3].mean()))
    print(f"re-runs, given class, T={T}, m={m}: {len(pick)} start states x {R_RE}; formula - re-runs:"
          f" plain {dif[:, 0].mean():+.3f} [{RERUN[T]['ci_plain'][0]:+.3f},{RERUN[T]['ci_plain'][1]:+.3f}],"
          f" grid {dif[:, 1].mean():+.3f} [{RERUN[T]['ci_grid'][0]:+.3f},{RERUN[T]['ci_grid'][1]:+.3f}];"
          f" unfinished continuations {100 * rows[:, 3].mean():.1f}%  ({time.time() - t0:.0f} s)", flush=True)

json.dump({"rows": [{k: (list(v) if isinstance(v, tuple) else v) for k, v in r.items()} for r in RES],
           "fit": {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in FIT.items()},
           "kappa": {f"{k[0]}|{k[1]}": [list(map(float, a)) for a in v] for k, v in KAP.items()},
           "rerun": RERUN, "grids": GRIDS}, open(OUT / "results_exp1b_steps.json", "w"), indent=1, default=float)

# ---- figures ----
STY = {"plain": ("#d62728", "o", "Bessel formula"), "grid": ("#2a6fdb", "s", "formula + grid shift"),
       "learned": ("#7f7f7f", "^", "rule learned at T=1000"), "exit": ("#2e9e4f", "x", "diagnostic: levels where seen")}
fig, ax = plt.subplots(len(M_LEVS), len(CASES), figsize=(4.2 * len(CASES), 3.6 * len(M_LEVS)), sharex=True)
for i, m in enumerate(M_LEVS):
    for j, (cname, _) in enumerate(CASES):
        rr = [r for r in RES if r["case"] == cname and r["m"] == m]
        h = np.array([r["h"] for r in rr])
        for k, (c, mk, lab) in STY.items():
            y = np.array([r[k + "_err"] for r in rr])
            e = np.array([[y[n] - rr[n][k + "_ci"][0], rr[n][k + "_ci"][1] - y[n]] for n in range(len(rr))]).T
            ax[i, j].errorbar(h * (1 + 0.04 * list(STY).index(k)), y, yerr=e, fmt=mk + "-", ms=4, color=c, label=lab, capsize=2)
        ax[i, j].axhline(0, color="k", lw=0.8)
        ax[i, j].set_xscale("log")
        ax[i, j].set_xticks(h); ax[i, j].set_xticklabels([str(r["T"]) for r in rr])
        ax[i, j].xaxis.set_minor_formatter(plt.NullFormatter())
        ax[i, j].set_title(f"{cname}, m = {m}", fontsize=10)
        if i == len(M_LEVS) - 1:
            ax[i, j].set_xlabel("steps T (step size 1/(T-1), log scale)")
    ax[i, 0].set_ylabel("prediction - observation")
ax[0, 0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(OUT / "exp1b_error_vs_step.png", dpi=150); plt.show()

fig, ax = plt.subplots(1, len(CASES), figsize=(4.2 * len(CASES), 3.4), sharey=False)
mids = 0.5 * (KBANDS[:-1] + KBANDS[1:])
for j, (cname, wc) in enumerate(CASES):
    for n, T in enumerate(GRIDS):
        k, lo, hi = KAP[(cname, T)]
        ax[j].errorbar(mids + 0.006 * (n - 2), k, yerr=[k - lo, hi - k], fmt="o-", ms=3, capsize=2,
                       color=plt.cm.viridis(n / (len(GRIDS) - 1)), label=f"T={T}")
    ax[j].axhline(wc, color="k", lw=0.8, ls="--")
    ax[j].set_title(f"{cname}: theory kappa = {wc:g}", fontsize=10); ax[j].set_xlabel("pi")
ax[0].set_ylabel("kappa = sum(dpi) / sum(dpi^2/pi)"); ax[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(OUT / "exp1b_local_kappa.png", dpi=150); plt.show()
print(f"total {time.time() - t0:.0f} s; saved results_exp1b_steps.json, exp1b_error_vs_step.png, exp1b_local_kappa.png")
