# === Cell C. Calibrate the OLD classifier on the model's own paths: one temperature per 10 steps ===
# Fit 30 temperatures on the states in Xm, then evaluate on fresh paths in Xh.
if "Xm" not in globals():
    Xm, Tm, Ym = model_states(6000)
if "Xh" not in globals():
    Xh, Th, Yh = model_states(1000, seed=7777)

NB = 30
def blk(t):                                    # time step -> block 0..29
    return (t * NB) // sched.T

@torch.no_grad()
def logits_of(model, X, Tt):
    return torch.cat([model(X[i:i + 4096].to(DEVICE).float(), Tt[i:i + 4096].to(DEVICE)).float().cpu()
                      for i in range(0, len(Tt), 4096)])

Lm, Lh = logits_of(clf_data, Xm, Tm), logits_of(clf_data, Xh, Th)
grid = torch.exp(torch.linspace(float(np.log(0.1)), float(np.log(20.0)), 300))
tau = torch.ones(NB)
for b in range(NB):
    m = (blk(Tm) == b) & (Tm > 0)              # t = 0 also holds the finished images, labelled by themselves
    tau[b] = grid[torch.stack([F.cross_entropy(Lm[m] / g, Ym[m]) for g in grid]).argmin()]

def ce_tau(L, Tt, Y, tau_):
    return F.cross_entropy(L / tau_[blk(Tt)][:, None], Y).item()
print("temperature per block of 10 steps, from clean (t=0) to noise (t=T):")
print(np.round(tau.numpy(), 2))
print(f"loss on fresh paths: old clf {ce_tau(Lh, Th, Yh, torch.ones(NB)):.3f} -> calibrated {ce_tau(Lh, Th, Yh, tau):.3f}")

class Tempered(nn.Module):
    def __init__(self, base, tau):
        super().__init__()
        self.base = base
        self.register_buffer("tau", tau.clone().to(DEVICE))
    def forward(self, x, t):
        return self.base(x, t) / self.tau[blk(t)][:, None]

clf_cal = Tempered(clf_data, tau).eval()
torch.save(tau, OUT / "tau_calibration.pt")

# the same runs as in cell B, now guided by the calibrated classifier
clf = clf_cal
t0_ = time.time()
runs_c = {"w0": sample_record(2000, seed=11)}
for w in [1.0, 2.0, 4.0]:
    tgt = np.arange(800) % 10
    runs_c[f"w{w:g}"] = sample_record(800, w=w, target=tgt, seed=int(200 + w)) + (tgt,)
clf = clf_data
print(f"sampling: {(time.time() - t0_) / 60:.1f} min")

res_c = {"w0": unguided_stats(runs_c["w0"])}
for w in [1.0, 2.0, 4.0]:
    res_c[f"w{w:g}"] = guided_stats(runs_c[f"w{w:g}"], w)
rows_c = [("z variance (theory 1)", "1", "w0", "z_var"),
          ("calibration error along path", "0", "w0", "ece_path"),
          ("drift, final class", "1", "w0", "kappa_final"),
          ("drift, other classes", "-1", "w0", "kappa_other"),
          ("min law KS D, unguided", "0", "w0", "minlaw_D")]
for w in [1, 2, 4]:
    rows_c += [(f"drift at w={w}", f"{w}", f"w{w}", "kappa"),
               (f"target class share at w={w}", "1", f"w{w}", "target_acc"),
               (f"min law KS D at w={w}", "0", f"w{w}", "minlaw_D")]
fmt = lambda v: "-" if v is None else f"{v:.2f}"
print(f"\n{'':34s}{'theory':>9s}{'old clf':>10s}{'calibrated':>12s}")
for name, th, key, field in rows_c:
    print(f"{name:34s}{th:>9s}{fmt(res_m['old'].get(key, {}).get(field)):>10s}{fmt(res_c[key].get(field)):>12s}")
json.dump({"tau": tau.tolist(), "calibrated": res_c}, open(OUT / "results_calibrated.json", "w"), indent=1)

# Bessel signature: old vs calibrated
sig_bins = np.array([0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.97])
sig_mid = np.sqrt(sig_bins[:-1] * sig_bins[1:])
def sig_of(run, guided):
    if guided:
        PI, DA, PI_end, X, c = run
    else:
        PI, DA, PI_end, X = run
        c = data_label(X)
    ar = np.arange(len(c))
    p, q = PI[:, ar, c].astype(np.float64), DA[:, ar, c].astype(np.float64)
    dp, p0, q0 = p[1:] - p[:-1], p[:-1], q[:-1]
    out = []
    for lo, hi in zip(sig_bins[:-1], sig_bins[1:]):
        m = (p0 >= lo) & (p0 < hi)
        out.append(dp[m].sum() / (q0[m] / p0[m]).sum() if m.sum() > 200 else np.nan)
    return np.array(out)

sig_lab = {"w0": "no guidance, final class (theory 1)", "w1": "w = 1 (theory 1)",
           "w2": "w = 2 (theory 2)", "w4": "w = 4 (theory 4)"}
sig_col = {"w0": "gray", "w1": "#8fb0e8", "w2": "#4a78d0", "w4": "#1f3f9a"}
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
for ax, (title, R) in zip(axes, [("old clf", runs), ("calibrated clf", runs_c)]):
    for k in ["w0", "w1", "w2", "w4"]:
        s = sig_of(R[k], k != "w0")
        ax.plot(sig_mid, s, "o-", color=sig_col[k], label=sig_lab[k])
        print(f"{title:15s}{k}: push*pi by bin = {np.round(s, 2)}")
    for h in [1, 2, 4]:
        ax.axhline(h, ls="--", lw=0.8, color="#4a78d0")
    ax.set_xscale("log"); ax.set_title(title); ax.set_xlabel("confidence pi")
axes[0].set_ylabel("push x pi   (flat = Bessel, height = effective w)")
axes[1].legend(loc="lower left", fontsize=9)
plt.tight_layout(); plt.savefig(OUT / "bessel_signature_calibrated.png", dpi=160); plt.show()
