# === Cell F1 (Fashion-MNIST copy, after "Run all"). Prepare what cells C and D need ===
clf_data = clf                                   # the classifier trained on real noised images

@torch.no_grad()
def model_states(n, keep_frac=0.1, batch=1000, seed=1000, clip=CFG["clip_x0"]):
    # run the model WITHOUT guidance, keep ~10% of the states per step, label each path by its finished image
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    cpu_gen = torch.Generator().manual_seed(seed)
    T = sched.T
    Xs, Ts, Ys = [], [], []
    for b0 in range(0, n, batch):
        nb = min(batch, n - b0)
        x = torch.randn(nb, 1, 28, 28, device=DEVICE, generator=gen)
        bx, bt, bi = [], [], []
        for ts in reversed(range(T)):
            keep = (torch.rand(nb, generator=cpu_gen) < keep_frac).nonzero().squeeze(1)
            if len(keep):
                bx.append(x[keep.to(DEVICE)].half().cpu())
                bt.append(torch.full((len(keep),), ts, dtype=torch.long))
                bi.append(keep)
            t = torch.full((nb,), ts, device=DEVICE, dtype=torch.long)
            mean, var = p_mean_var(x, t, clip)
            x = mean + var.sqrt() * torch.randn(x.shape, device=DEVICE, generator=gen) if ts > 0 else mean
        y = clf_data(x, torch.zeros(nb, device=DEVICE, dtype=torch.long)).argmax(1).cpu()
        Xs += bx + [x.half().cpu()]
        Ts += bt + [torch.zeros(nb, dtype=torch.long)]
        Ys += [y[i] for i in bi] + [y]
        print(f"  states batch {b0 // batch + 1}: done")
    return torch.cat(Xs), torch.cat(Ts), torch.cat(Ys)

@torch.no_grad()
def data_label(X):
    # class of the finished image, always judged by the old classifier at t = 0
    out = []
    for i in range(0, len(X), 500):
        xb = X[i:i + 500].to(DEVICE)
        out.append(clf_data(xb, torch.zeros(len(xb), device=DEVICE, dtype=torch.long)).argmax(1).cpu())
    return torch.cat(out).numpy()

def ece_path(PI, final, fracs=(0.3, 0.5, 0.7, 0.9)):
    T = PI.shape[0]
    hit = (final[:, None] == np.arange(10)[None]).astype(float).ravel()
    out = []
    for f in fracs:
        p = PI[int(f * (T - 1))].astype(np.float64).ravel()
        idx = np.clip((p * 10).astype(int), 0, 9)
        out.append(sum(abs(p[idx == b].mean() - hit[idx == b].mean()) * (idx == b).mean()
                       for b in range(10) if (idx == b).any()))
    return float(np.mean(out))

def unguided_stats(run):
    PI, DA, PI_end, X = run
    final = data_label(X)
    dPI = PI[1:].astype(np.float64) - PI[:-1]
    q = DA[:-1].astype(np.float64)
    pi0 = PI[:-1].astype(np.float64)
    m = q > 1e-10
    z = dPI[m] / np.sqrt(q[m])
    isfin = np.broadcast_to(final[None, :, None] == np.arange(10)[None, None, :], pi0.shape)
    ins = (pi0 > 1e-4) & (pi0 < 0.999)
    oth = (~isfin) & (pi0 > 1e-3) & (pi0 < 1 - 1e-4)
    ar = np.arange(len(final))
    path = np.concatenate([PI[:, ar, final], PI_end[None, ar, final]], 0).astype(np.float64)
    ok = PI_end[ar, final] > 0.99
    u = min_law_u(path[0, ok], np.minimum(path.min(0)[ok], path[0, ok]), 1.0)
    return {"z_var": float(z.var()), "ece_path": ece_path(PI, final),
            "kappa_final": kappa(dPI[isfin & ins], q[isfin & ins], pi0[isfin & ins]),
            "kappa_other": kappa(dPI[oth], q[oth], 1 - pi0[oth]),
            "minlaw_D": float(stats.kstest(u, "uniform").statistic) if ok.sum() > 10 else float("nan")}

def guided_stats(run, w):
    PIg, DAg, PIg_end, Xg, tgt = run
    ar = np.arange(len(tgt))
    p = PIg[:, ar, tgt].astype(np.float64)
    qq = DAg[:, ar, tgt].astype(np.float64)
    dp = p[1:] - p[:-1]
    mm = (p[:-1] > 1e-4) & (p[:-1] < 0.999)
    path = np.concatenate([p, PIg_end[None, ar, tgt]], 0)
    ok = PIg_end[ar, tgt] > 0.99
    u = min_law_u(path[0, ok], np.minimum(path.min(0)[ok], path[0, ok]), w)
    return {"kappa": kappa(dp[mm], qq[:-1][mm], p[:-1][mm]),
            "target_acc": float((data_label(Xg) == tgt).mean()),
            "minlaw_D": float(stats.kstest(u, "uniform").statistic) if ok.sum() > 10 else float("nan")}

res_m = {"old": {"w0": unguided_stats(runs["w0"])}}
for w in [1.0, 2.0, 4.0]:
    res_m["old"][f"w{w:g}"] = guided_stats(runs[f"w{w:g}"], w)
print({k: {f: round(v, 2) for f, v in d.items()} for k, d in res_m["old"].items()})

t0_ = time.time()
Xm, Tm, Ym = model_states(6000)                  # model paths for the calibration (cell C)
Xh, Th, Yh = model_states(1000, seed=7777)       # fresh paths to check it
print(f"pairs: {len(Ym)} + {len(Yh)}  ({(time.time() - t0_) / 60:.1f} min)")
