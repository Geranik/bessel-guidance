# === Cell F. Fair comparison of diagnostics on the SAME unguided paths: old vs calibrated classifier ===
# Without guidance a path does not depend on the classifier, so both classifiers are read on identical paths.
# Each path's own final class is the outcome: no regenerations are needed (as in Jaiswal & Farooque, Sec. 6.3).
# Diagnostics: (1) classwise ECE (our earlier metric), (2) standard top-label ECE, overall and per block of
# 10 steps (per-step ECE as in Ma et al.), (3) Bessel drift: final class (theory 1), other classes (theory -1).
import time
t0_ = time.time()
N_F = 1000
if "clf_data" not in globals():
    clf_data = clf
NB = 30
def blk(t):
    return (t * NB) // sched.T
tau_t = torch.load(OUT / "tau_calibration.pt", weights_only=True).to(DEVICE)        # temperature per block of 10 steps (cell C)

def record_both(n, seed, batch=250):
    # pi and dA = var * |grad pi_c|^2 for every class, for the old (tau = 1) and calibrated (tau = tau_t) classifier
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    T = sched.T
    P = {k: np.zeros((T, n, 10), np.float32) for k in ["old", "cal"]}
    A = {k: np.zeros((T, n, 10), np.float32) for k in ["old", "cal"]}
    finals = []
    for b0 in range(0, n, batch):
        nb = min(batch, n - b0)
        x = torch.randn(nb, 1, 28, 28, device=DEVICE, generator=gen)
        for i, ts in enumerate(reversed(range(T))):
            t = torch.full((nb,), ts, device=DEVICE, dtype=torch.long)
            xg = x.detach().requires_grad_(True)
            with torch.enable_grad():
                logits = clf_data(xg, t)
                J = torch.stack([torch.autograd.grad(logits[:, c].sum(), xg, retain_graph=(c < 9))[0].flatten(1)
                                 for c in range(10)], 1)                       # (nb, 10, 784): d logit_c / dx
            with torch.no_grad():
                mean, var = p_mean_var(x, t, CFG["clip_x0"])
                for key, tau in [("old", 1.0), ("cal", float(tau_t[blk(ts)]))]:
                    p = F.softmax(logits.detach() / tau, 1)
                    gp = p[:, :, None] * (J - (p[:, :, None] * J).sum(1, keepdim=True)) / tau   # d p_c / dx
                    P[key][i, b0:b0 + nb] = p.cpu().numpy()
                    A[key][i, b0:b0 + nb] = (var.view(-1, 1) * gp.pow(2).sum(2)).cpu().numpy()
                x = mean + var.sqrt() * torch.randn(x.shape, device=DEVICE, generator=gen) if ts > 0 else mean
        finals.append(x.detach().cpu())
        print(f"  batch {b0 // batch + 1}: done")
    return P, A, torch.cat(finals)

P, A, Xf = record_both(N_F, seed=4242)
with torch.no_grad():
    final = torch.cat([clf_data(Xf[i:i + 500].to(DEVICE), torch.zeros(len(Xf[i:i + 500]), device=DEVICE, dtype=torch.long)).argmax(1).cpu()
                       for i in range(0, len(Xf), 500)]).numpy()
T = sched.T
hit = final[None, :, None] == np.arange(10)[None, None, :]

def ece_bins(conf, correct, nbins=10):
    idx = np.clip((conf * nbins).astype(int), 0, nbins - 1)
    return float(sum((idx == b).mean() * abs(conf[idx == b].mean() - correct[idx == b].mean())
                     for b in range(nbins) if (idx == b).any()))

def diagnostics(Pk, Ak):
    Pk, Ak = Pk.astype(np.float64), Ak.astype(np.float64)
    out = {"ece_classwise": ece_bins(Pk.ravel(), np.broadcast_to(hit, Pk.shape).ravel())}
    conf, corr = Pk.max(2), Pk.argmax(2) == final[None, :]
    out["ece_top"] = ece_bins(conf.ravel(), corr.ravel())
    t_of_step = T - 1 - np.arange(T)
    per_block = np.array([ece_bins(conf[blk(t_of_step) == b].ravel(), corr[blk(t_of_step) == b].ravel()) for b in range(NB)])
    out["ece_top_by_block"] = per_block.tolist()
    out["ece_top_worst"], out["worst_block_t"] = float(per_block.max()), int(per_block.argmax() * 10)
    dP, q, p0 = Pk[1:] - Pk[:-1], Ak[:-1], Pk[:-1]
    isfin = np.broadcast_to(hit, p0.shape)
    ins = isfin & (p0 > 1e-4) & (p0 < 0.999)
    oth = (~isfin) & (p0 > 1e-3) & (p0 < 1 - 1e-4)
    out["kappa_final"] = float(dP[ins].sum() / (q[ins] / p0[ins]).sum())
    out["kappa_other"] = float(dP[oth].sum() / (q[oth] / (1 - p0[oth])).sum())
    return out

res_F = {k: diagnostics(P[k], A[k]) for k in ["old", "cal"]}
rows_F = [("classwise ECE, all steps", "0", "ece_classwise"),
          ("top-label ECE, all steps", "0", "ece_top"),
          ("top-label ECE, worst block of 10 steps", "0", "ece_top_worst"),
          ("Bessel drift, final class", "1", "kappa_final"),
          ("Bessel drift, other classes", "-1", "kappa_other")]
print(f"\n{'':42s}{'ideal':>7s}{'old':>9s}{'calibrated':>12s}")
for name, ideal, key in rows_F:
    print(f"{name:42s}{ideal:>7s}{res_F['old'][key]:9.3f}{res_F['cal'][key]:12.3f}")
for k in ["old", "cal"]:
    print(f"worst block, {k}: t = {res_F[k]['worst_block_t']}..{res_F[k]['worst_block_t'] + 9}")
json.dump(res_F, open(OUT / "results_diagnostics.json", "w"), indent=1)

tb = np.arange(NB) * 10 + 4.5
plt.figure(figsize=(7, 3.5))
plt.plot(tb, res_F["old"]["ece_top_by_block"], "o-", color="#9a9a9a", label="old")
plt.plot(tb, res_F["cal"]["ece_top_by_block"], "o-", color="#1f3f9a", label="calibrated")
plt.gca().invert_xaxis(); plt.xlabel("step t (generation goes to the right)"); plt.ylabel("top-label ECE in the block")
plt.legend(); plt.tight_layout(); plt.savefig(OUT / "ece_by_time.png", dpi=160); plt.show()
print(f"time: {(time.time() - t0_) / 60:.1f} min")
