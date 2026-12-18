# === Cell G. Compute cost of checking the calibrated classifier under guidance ===
# Same question, two checks (calibrated classifier, guidance w = 2):
#  A) re-runs: stop guidance at step T_STOP, finish the picture WITHOUT guidance, compare the final class with pi
#     at the stop. Cost: T_STOP extra denoiser calls per re-run (one re-run per state, the cheapest version).
#  B) one-step check: at every guided step, compare pi after the same step taken WITHOUT the push with pi before.
#     Cost: no extra denoiser calls (the step is computed anyway), one extra classifier call per step.
# An honest pi does not drift: A) final share = pi at the stop, B) the natural parts sum to 0.
# Evidence = z-score of the drift; compute = extra calls, in denoiser-call equivalents (measured on this GPU).
import time
t0_ = time.time()
W_G, N_G, T_STOP = 2.0, 1000, 150
if "clf_data" not in globals():
    clf_data = clf
if "clf_cal" not in globals():
    NB = 30
    def blk(t):
        return (t * NB) // sched.T
    class Tempered(nn.Module):
        def __init__(self, base, tau):
            super().__init__()
            self.base = base
            self.register_buffer("tau", tau.clone().to(DEVICE))
        def forward(self, x, t):
            return self.base(x, t) / self.tau[blk(t)][:, None]
    clf_cal = Tempered(clf_data, torch.load(OUT / "tau_calibration.pt", weights_only=True)).eval()
clf_g = clf_cal

# --- price of one denoiser call vs one classifier call, measured here ---
def timeit(fn, reps=10):
    if DEVICE.type == "cuda": torch.cuda.synchronize()
    s = time.time()
    for _ in range(reps): fn()
    if DEVICE.type == "cuda": torch.cuda.synchronize()
    return (time.time() - s) / reps
xb_ = torch.randn(250, 1, 28, 28, device=DEVICE); tb_ = torch.full((250,), T_STOP, device=DEVICE, dtype=torch.long)
with torch.no_grad():
    t_unet, t_cf = timeit(lambda: net(xb_, tb_)), timeit(lambda: clf_g(xb_, tb_))
r_cf = t_cf / t_unet
print(f"one classifier call = {r_cf:.2f} denoiser calls")

def guided_with_split(n, w, target, seed, batch=250):
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    S_B, stop_x, stop_p = [], [], []
    for b0 in range(0, n, batch):
        nb = min(batch, n - b0); ar = torch.arange(nb, device=DEVICE)
        tg = torch.as_tensor(np.asarray(target[b0:b0 + nb]), device=DEVICE)
        x = torch.randn(nb, 1, 28, 28, device=DEVICE, generator=gen)
        nat = torch.zeros(nb, device=DEVICE)
        for ts in reversed(range(sched.T)):
            t = torch.full((nb,), ts, device=DEVICE, dtype=torch.long)
            xg = x.detach().requires_grad_(True)
            with torch.enable_grad():
                logp = F.log_softmax(clf_g(xg, t), 1)
                g = torch.autograd.grad(logp[ar, tg].sum(), xg)[0]
            with torch.no_grad():
                p = logp.detach().exp()[ar, tg]
                if ts == T_STOP:
                    stop_x.append(x.clone()); stop_p.append(p.clone())
                mean, var = p_mean_var(x, t, CFG["clip_x0"])
                if ts > 0:
                    x_no = mean + var.sqrt() * torch.randn(x.shape, device=DEVICE, generator=gen)   # the step without the push
                    nat += F.softmax(clf_g(x_no, t - 1), 1)[ar, tg] - p                         # B: natural part
                    x = x_no + w * var * g                                                       # the real guided step
                else:
                    x = mean + w * var * g
        S_B.append(nat.cpu())
        print(f"  guided batch {b0 // batch + 1}: done")
    return torch.cat(S_B).numpy(), torch.cat(stop_x), torch.cat(stop_p).cpu().numpy()

@torch.no_grad()
def finish_from(x, t_start, seed, batch=250):
    gen = torch.Generator(device=DEVICE).manual_seed(seed); out = []
    for b0 in range(0, len(x), batch):
        xb = x[b0:b0 + batch].clone()
        for ts in range(t_start, -1, -1):
            mean, var = p_mean_var(xb, torch.full((len(xb),), ts, device=DEVICE, dtype=torch.long), CFG["clip_x0"])
            xb = mean + var.sqrt() * torch.randn(xb.shape, device=DEVICE, generator=gen) if ts > 0 else mean
        out.append(clf_data(xb, torch.zeros(len(xb), device=DEVICE, dtype=torch.long)).argmax(1).cpu())
    return torch.cat(out).numpy()

tgt_G = np.arange(N_G) % 10
S_B, X_stop, P_stop = guided_with_split(N_G, W_G, tgt_G, seed=2468)
D_A = (finish_from(X_stop, T_STOP, seed=1357) == tgt_G).astype(float) - P_stop      # A: came true minus promised

ns = np.unique(np.round(np.geomspace(20, N_G, 14)).astype(int))
def z_curve(stat):
    return np.array([-stat[:n].mean() / (stat[:n].std(ddof=1) / np.sqrt(n)) for n in ns])
zA, zB = z_curve(D_A), z_curve(S_B)
costA = ns * (T_STOP + 1.0)                 # re-run: T_STOP + 1 denoiser calls per state (+ one final label)
costB = ns * (sched.T - 1) * r_cf           # one extra classifier call per guided step
def cost_to(z, cost, level=3.0):
    ok = np.where(z >= level)[0]
    return float(cost[ok[0]]) if len(ok) else float("nan")

print(f"\nA) re-runs from t={T_STOP}: pi at stop {P_stop.mean():.2f}, came true {P_stop.mean() + D_A.mean():.2f}, "
      f"z = {zA[-1]:.1f} for {costA[-1]:,.0f} extra denoiser calls")
print(f"B) one-step check: natural parts per path {S_B.mean():+.3f} (honest: 0), "
      f"z = {zB[-1]:.1f} for {costB[-1]:,.0f} denoiser-call equivalents")
print(f"compute to reach z = 3:  A {cost_to(zA, costA):,.0f}   B {cost_to(zB, costB):,.0f}")
json.dump({"r_classifier_vs_denoiser": r_cf, "ns": ns.tolist(), "zA": zA.tolist(), "zB": zB.tolist(),
           "costA": costA.tolist(), "costB": costB.tolist(), "mean_DA": float(D_A.mean()), "mean_SB": float(S_B.mean())},
          open(OUT / "results_cost.json", "w"), indent=1)

plt.figure(figsize=(7, 4))
plt.plot(costA, zA, "o-", color="#9a9a9a", label=f"A: re-runs from step {T_STOP}")
plt.plot(costB, zB, "o-", color="#1f3f9a", label="B: one-step check during generation")
plt.axhline(3, ls="--", color="k", lw=0.8, label="z = 3: clearly visible")
plt.xscale("log"); plt.xlabel("extra compute, in denoiser calls"); plt.ylabel("evidence that pi lies (z-score)")
plt.title(f"guidance w = {W_G:g}, calibrated classifier"); plt.legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUT / "cost_vs_evidence.png", dpi=160); plt.show()
print(f"time: {(time.time() - t0_) / 60:.1f} min")
