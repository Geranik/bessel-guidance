# === Experiment 1: can one formula predict dips for every generator, with no tuning? ===
# Generators differ in speed (T), noise schedule and complexity (D, K); in each one pi is exact.
# Event: start when pi first reaches A_LEV; "dip" = pi falls to m before it rises to B_LEV.
# Predictions, all made without looking at this generator's outcomes:
#   Bessel       P(dip | x) = (s(b) - s(x)) / (s(b) - s(m)), s from the effective weight (0, 1 or w)
#   Bessel+grid  the same with both levels moved away by 0.583*sqrt(clock step) near them
#                (the path is seen only at grid points; uses the helper's clock, not outcomes)
#   learned      dip frequency by start value, learned on G0 only and carried over unchanged
#   direct       re-runs from the very start states (Monte Carlo), on two generators
# Stopping follows the formula; nothing is selected by the finished picture. Paths that end between
# the levels are censored: the observed share is then an interval (censored counted as no dip / as dip).
# "class" in case 2 is the latent mixture label: each (path, class) pair has weight pi_end[class].
# Uncertainty: the classes of one trajectory are dependent, so intervals come from a bootstrap over whole
# trajectories (each keeps all its classes); the clock near the levels used by the grid shift is re-estimated
# in every replicate. A prediction counts as consistent when 0 lies in the 95% interval of
# prediction - observation (censored paths counted both ways). The old binomial z over (path, class) pairs
# treated those pairs as independent; it is printed only for comparison.
import matplotlib.pyplot as plt
try:
    Gen
except NameError:
    exec((SRC / "ideal_lab.py").read_text(encoding="utf-8"))

A_LEV, B_LEV, M_LEVS = 0.3, 0.9, (0.1, 0.2)
N_PATHS, W_GUIDE, B1 = 1000, 2.0, 0.5826
GENS = [dict(D=40, K=4, schedule="linear", T=1000),     # G0: the learned rule is fitted here
        dict(D=40, K=4, schedule="linear", T=250),
        dict(D=40, K=4, schedule="cosine", T=1000),
        dict(D=40, K=4, schedule="cosine", T=250),
        dict(D=20, K=2, schedule="linear", T=1000),
        dict(D=20, K=2, schedule="linear", T=250),
        dict(D=20, K=2, schedule="cosine", T=1000),
        dict(D=20, K=2, schedule="cosine", T=250)]
CASES = [("unguided, any class", 0.0), ("unguided, given class", 1.0), (f"guided w={W_GUIDE:g}", W_GUIDE)]
XBINS = np.array([A_LEV, 0.33, 0.37, 0.45, 0.6, B_LEV])


def dip_events(path, m, a=A_LEV, b=B_LEV):
    """path (S, n). Returns start value x, outcome ev (1 dip, 0 reached b first, -1 censored,
    -2 never reached a, -3 jumped over b at once) and the start step."""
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
    return x, np.where(has, ev, -2), ia


def p_bessel(x, m, w, b=B_LEV):
    return (s_fun(b, w) - s_fun(x, w)) / (s_fun(b, w) - s_fun(m, w))


def grid_shift(P, Q, y, half=0.03):
    sel = np.abs(P - y) < half
    return B1 * np.sqrt(Q[sel]).mean() if sel.any() else 0.0


def case_data(rec, final_pi, w_eff, target=None):
    """(path, clock, weight) with one column per tracked (path, class)."""
    PI, Q, pend = rec["honest"]["PI"], rec["honest"]["Q"], rec["honest"]["pend"]
    full = np.concatenate([PI, pend[None]], 0).astype(np.float64)
    N = full.shape[1]
    if target is not None:
        a = np.arange(N)
        return full[:, a, target], Q[:, a, target].astype(np.float64), np.ones(N)
    wts = np.ones(N * 10) if w_eff == 0.0 else final_pi.reshape(-1).astype(np.float64)
    return full.reshape(full.shape[0], -1), Q.reshape(Q.shape[0], -1).astype(np.float64), wts


t0 = time.time()
rows, learned, store, BOOT = [], {}, {}, {}
N_BOOT = 2000
for gi, spec in enumerate(GENS):
    G = Gen(**spec)
    rec_u, _, _ = sample(G, N_PATHS, seed=11 + gi)
    pend_true = rec_u["honest"]["pend"]                  # honest helper = exact posterior of the finished sample
    tgt = np.random.default_rng(500 + gi).integers(0, 10, N_PATHS)
    rec_g, _, _ = sample(G, N_PATHS, w=W_GUIDE, target=tgt, seed=600 + gi)
    for cname, w_eff in CASES:
        path, Qc, wt = case_data(rec_g, None, w_eff, tgt) if w_eff == W_GUIDE else case_data(rec_u, pend_true, w_eff)
        tid = np.arange(N_PATHS) if w_eff == W_GUIDE else np.repeat(np.arange(N_PATHS), 10)   # trajectory of each column
        sq = np.sqrt(Qc)
        for m in M_LEVS:
            x, ev, _ = dip_events(path, m)
            st = ev >= -1                                 # started and did not jump over b at once
            cen, dip = ev == -1, ev == 1
            W_ = wt[st].sum()
            low, high = (wt * dip).sum() / W_, (wt * (dip | cen)).sum() / W_
            n_eff = W_ ** 2 / (wt[st] ** 2).sum()
            mid = 0.5 * (low + high)
            se = np.sqrt(max(mid * (1 - mid), 1e-4) / n_eff)
            pb = (wt[st] * p_bessel(x[st], m, w_eff)).sum() / W_
            P_ = path[:-1]
            cm, cb = grid_shift(P_, Qc, m), grid_shift(P_, Qc, B_LEV)
            pg = (wt[st] * p_bessel(x[st], m - cm, w_eff, b=B_LEV + cb)).sum() / W_
            key = (cname, m)
            xb = np.clip(np.digitize(x[st], XBINS) - 1, 0, len(XBINS) - 2)
            if gi == 0:                                   # learn the rule on G0
                d_ = (ev[st] == 1).astype(float); ww = wt[st]
                fr = np.array([(ww * d_)[xb == j].sum() / ww[xb == j].sum() if (xb == j).sum() >= 20 else np.nan
                               for j in range(len(XBINS) - 1)])
                learned[key] = np.where(np.isnan(fr), np.nanmean(fr), fr)
            pl = (wt[st] * learned[key][xb]).sum() / W_
            # per-trajectory sums for the bootstrap over whole trajectories
            near_m, near_b = np.abs(P_ - m) < 0.03, np.abs(P_ - B_LEV) < 0.03
            xb_all = np.clip(np.digitize(x, XBINS) - 1, 0, len(XBINS) - 2)
            percol = np.stack([st, dip, cen, np.where(st, p_bessel(x, m, w_eff), 0.0),
                               np.where(st, learned[key][xb_all], 0.0)], 1) * wt[:, None]
            lev = np.stack([(sq * near_m).sum(0), near_m.sum(0), (sq * near_b).sum(0), near_b.sum(0)], 1)
            arr = np.zeros((N_PATHS, 9))
            np.add.at(arr, tid, np.concatenate([percol, lev], 1))
            keep = np.where(st)[0]
            BOOT[(gi, cname, m)] = (arr, x[keep], wt[keep], tid[keep])
            rows.append(dict(gen=G.name, gi=gi, case=cname, w_eff=w_eff, m=m, n_eff=float(n_eff),
                             censored=float((wt * cen).sum() / W_), low=float(low), high=float(high), se=float(se),
                             bessel=float(pb), bessel_grid=float(pg), learned=float(pl)))
    store[gi] = G
    del rec_u, rec_g
    print(f"G{gi} {G.name}: done, {time.time() - t0:.0f} s", flush=True)


def boot_eval(arr, xs, ws, tids, m, w_eff, K):
    """shares and predictions for trajectory multiplicities K (B x N; a row of ones = the data as observed)."""
    tot = K @ arr
    W = tot[:, 0]
    low, high = tot[:, 1] / W, (tot[:, 1] + tot[:, 2]) / W
    cm = B1 * np.where(tot[:, 6] > 0, tot[:, 5] / np.maximum(tot[:, 6], 1), 0.0)
    cb = B1 * np.where(tot[:, 8] > 0, tot[:, 7] / np.maximum(tot[:, 8], 1), 0.0)
    Kc = K[:, tids] * ws[None]
    with np.errstate(divide="ignore", invalid="ignore"):
        pg = (Kc * p_bessel(xs[None], (m - cm)[:, None], w_eff, b=(B_LEV + cb)[:, None])).sum(1) / W
    return dict(low=low, high=high, bessel=tot[:, 3] / W, bessel_grid=pg, learned=tot[:, 4] / W)


rgb = np.random.default_rng(1)
METHODS = ("bessel", "bessel_grid", "learned")
for r in rows:
    arr, xs, ws, tids = BOOT[(r["gi"], r["case"], r["m"])]
    pt = {k: float(v[0]) for k, v in boot_eval(arr, xs, ws, tids, r["m"], r["w_eff"], np.ones((1, N_PATHS))).items()}
    assert abs(pt["low"] - r["low"]) < 1e-9 and abs(pt["bessel_grid"] - r["bessel_grid"]) < 1e-9
    K = rgb.multinomial(N_PATHS, np.full(N_PATHS, 1.0 / N_PATHS), size=N_BOOT).astype(np.float64)
    bs = boot_eval(arr, xs, ws, tids, r["m"], r["w_eff"], K)
    r["obs_ci"] = [float(np.nanquantile(bs["low"], 0.025)), float(np.nanquantile(bs["high"], 0.975))]
    for k in METHODS:
        r[k + "_err"] = r[k] - 0.5 * (r["low"] + r["high"])
        ci = [float(np.nanquantile(bs[k] - bs["high"], 0.025)), float(np.nanquantile(bs[k] - bs["low"], 0.975))]
        r[k + "_ci"], r[k + "_ok"] = ci, bool(ci[0] <= 0 <= ci[1])


def zgap(r, p):
    """distance from the prediction to the observed interval, in s.e. of a share p over n_eff paths (0 = inside)."""
    se = np.sqrt(max(p * (1 - p), 1e-4) / r["n_eff"])
    if p < r["low"]:
        return (p - r["low"]) / se
    if p > r["high"]:
        return (p - r["high"]) / se
    return 0.0


print(f"\nstart at pi = {A_LEV}; dip = pi falls to m before reaching {B_LEV}. err = prediction - observation,"
      f" [..] = 95% bootstrap interval over whole trajectories")
print(f"{'generator':24s} {'case':22s} {'m':>4s} {'observed':>13s} {'95% interval':>15s} {'cens':>5s}"
      f" {'Bessel err':>22s} {'+grid err':>22s} {'learned err':>22s}")
for r in rows:
    ob = f"{r['low']:.3f}" if r["censored"] < 0.005 else f"{r['low']:.3f}-{r['high']:.3f}"
    tag = "  (train)" if r["gi"] == 0 else ""
    cells = " ".join(f"{r[k + '_err']:+.3f} [{r[k + '_ci'][0]:+.3f},{r[k + '_ci'][1]:+.3f}]{'' if r[k + '_ok'] else '*'}"
                     for k in METHODS)
    print(f"{r['gen']:24s} {r['case']:22s} {r['m']:4.2f} {ob:>13s} [{r['obs_ci'][0]:.3f}, {r['obs_ci'][1]:.3f}]"
          f" {100 * r['censored']:4.1f}% {cells}{tag}")
print("  * = 0 outside the 95% interval")
print("\nsummary: share of rows with 0 inside the 95% bootstrap interval of prediction - observation"
      " (old count: |binomial z over (path, class) pairs| < 2)")
for meth in METHODS:
    for lab in ["T=1000", "T=250"]:
        for name, sub in [("all generators", [r for r in rows if r["gen"].endswith(lab)]),
                          ("new generators", [r for r in rows if r["gen"].endswith(lab) and r["gi"] > 0])]:
            ok = np.array([r[meth + "_ok"] for r in sub])
            zold = np.array([abs(zgap(r, r[meth])) < 2 for r in sub])
            err = np.array([r[meth + "_err"] for r in sub])
            print(f"  {meth:12s} {lab:7s} {name:15s}: {ok.sum()}/{len(ok)} (old {zold.sum()}/{len(zold)}),"
                  f" mean error {err.mean():+.3f}, mean |error| {np.abs(err).mean():.3f}")


# ---- direct numerical check: re-runs from the very start states, compared with the formula ----
def continue_batch(G, X0, I0, R, w, tgt, cls, seed):
    n = len(X0); rg = np.random.default_rng(seed)
    x = np.repeat(X0.astype(np.float64), R, 0); i0 = np.repeat(I0, R)
    tg = np.repeat(tgt, R); cl = np.repeat(cls, R)
    P = np.full((G.T + 1, n * R), np.nan)
    for i in range(int(I0.min()), G.T):
        t = G.T - 1 - i
        act = np.where(i0 <= i)[0]
        score, pi, sc = G.model(x[act], t)
        P[i, act] = pi[np.arange(len(act)), cl[act]]
        z = rg.standard_normal((len(act), G.D)) if t > 0 else 0.0
        xn = (x[act] + G.betas[t] * score) / np.sqrt(G.alphas[t]) + np.sqrt(G.betas[t]) * z
        if w:
            xn = xn + (w * G.betas[t] / np.sqrt(G.alphas[t])) * (sc[tg[act], np.arange(len(act))] - score)
        x[act] = xn
    _, pi, _ = G.model(x, 0)
    P[G.T] = pi[np.arange(n * R), cl]
    return P


direct = []
N_START, R_RE, M_DIRECT = 30, 40, 0.2
_old = globals().get("DIRECT_FROM")
if _old is not None and Path(_old).exists():
    direct = json.load(open(_old))["direct"]
    print(f"direct re-runs taken from {_old} (unchanged by the bootstrap)")
for gi in ([] if direct else [0, 3]):
    G = store[gi]
    for cname, w_eff in [CASES[0], CASES[2]]:
        tgt = np.random.default_rng(900 + gi).integers(0, 10, 4 * N_START)
        rec, _, X = sample(G, 4 * N_START, w=w_eff, target=tgt if w_eff else None, seed=950 + gi, keep_x=True)
        PI = np.concatenate([rec["honest"]["PI"], rec["honest"]["pend"][None]], 0).astype(np.float64)
        rgc = np.random.default_rng(7)
        if w_eff:
            cls = tgt
        else:       # a class that reaches A_LEV, picked at random per path
            reach = (PI >= A_LEV).any(0)
            cls = np.array([rgc.choice(np.where(r)[0]) if r.any() else 0 for r in reach])
        path = PI[:, np.arange(len(cls)), cls]
        x, ev, ia = dip_events(path, M_DIRECT)
        pick = np.where((ev >= 0) & (ia < G.T))[0][:N_START]
        P = continue_batch(G, X[ia[pick], pick], ia[pick], R_RE, w_eff, tgt[pick] if w_eff else cls[pick], cls[pick], 77)
        P = P.reshape(G.T + 1, len(pick), R_RE)
        p_num, p_th = [], []
        for j, jj in enumerate(pick):
            _, e2, _ = dip_events(P[ia[jj]:, j, :], M_DIRECT, a=-1.0)
            p_num.append(e2[e2 >= 0].mean()); p_th.append(p_bessel(x[jj], M_DIRECT, w_eff))
        p_num, p_th = np.array(p_num), np.array(p_th)
        noise = np.sqrt(np.clip(p_th * (1 - p_th), 1e-4, None) / R_RE).mean()
        direct.append(dict(gen=G.name, case=cname, n_states=len(pick), R=R_RE, m=M_DIRECT,
                           mean_abs_diff=float(np.abs(p_num - p_th).mean()), mean_diff=float((p_num - p_th).mean()),
                           binomial_noise=float(noise), p_num=p_num.tolist(), p_bessel=p_th.tolist()))
        print(f"direct re-runs, {G.name}, {cname}: mean |re-runs - formula| = {np.abs(p_num - p_th).mean():.3f},"
              f" mean signed {np.mean(p_num - p_th):+.3f} (re-run noise alone ~{noise:.3f});"
              f" {len(pick)} states x {R_RE} re-runs, {time.time() - t0:.0f} s", flush=True)

json.dump({"rows": rows, "direct": direct, "A": A_LEV, "B": B_LEV}, open(OUT / "results_exp1_transfer.json", "w"), indent=1)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.8))
cols = {0.0: "#2a6fdb", 1.0: "#e07b00", W_GUIDE: "#2e9e4f"}
for r in rows:
    c = cols[r["w_eff"]]
    mk = "o" if r["gen"].endswith("T=1000") else "s"
    mid = 0.5 * (r["low"] + r["high"])
    yerr = [[max(mid - r["obs_ci"][0], 0)], [max(r["obs_ci"][1] - mid, 0)]]
    ax[0].errorbar(r["bessel"], mid, yerr=yerr, fmt=mk, ms=4, color=c, alpha=0.8, mfc="white" if r["gi"] == 0 else c)
ax[0].plot([0, 1], [0, 1], "k--", lw=1)
ax[0].set_xlabel("Bessel prediction (no fitting)"); ax[0].set_ylabel("observed share of dips (95% bootstrap over trajectories)")
ax[0].set_title("circles T=1000, squares T=250; blue any class, orange given class,\ngreen guided; open = G0")
for d, mk in zip(direct, ["o", "s", "^", "D"]):
    ax[1].plot(d["p_bessel"], d["p_num"], mk, ms=4, alpha=0.7, label=f"{d['gen']}, {d['case']}")
ax[1].plot([0, 1], [0, 1], "k--", lw=1)
ax[1].set_xlabel("Bessel prediction for this start state"); ax[1].set_ylabel(f"re-runs ({R_RE} per state)")
ax[1].set_title(f"direct check, m = {M_DIRECT}"); ax[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig(OUT / "exp1_transfer.png", dpi=150)
if plt.get_backend().lower() != "agg":
    plt.show()
print(f"total {time.time() - t0:.0f} s; saved results_exp1_transfer.json and exp1_transfer.png")
