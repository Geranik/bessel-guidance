# === Cell H. The "loop": pi of the final class along unguided paths, old vs calibrated classifier ===
# If pi is honest (the model's own committor), two curves must coincide at every step, and the solid one
# can never go down:
#   solid  = average over paths of pi of the class the path actually ends in,
#   dashed = average over paths of sum_c pi_c^2 (what the classifier itself expects the solid curve to be).
# solid < dashed: the classifier promises more than comes true (overconfident); solid > dashed: underconfident.
# Nothing is trained here. Unguided paths do not depend on the classifier, so one run serves both classifiers.
# Needs sections 1-5 of the notebook (weights loaded from checkpoints, p_mean_var defined); section 6 is not needed.
import time
import numpy as np, torch, matplotlib.pyplot as plt

for _name in ["sched", "net", "clf", "p_mean_var", "CFG", "OUT", "DEVICE"]:
    assert _name in globals(), f"run sections 1-5 of the notebook first ({_name} is missing)"
clf_old = globals().get("clf_data", clf)              # the classifier trained on real noised images
NB = 30
tau = torch.load(OUT / "tau_calibration.pt", map_location="cpu", weights_only=True).float().numpy()   # block 0 = clean ... 29 = noise

@torch.no_grad()
def logits_along_paths(n, batch=1000, seed=21):
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    T_ = sched.T
    L_ = np.zeros((T_ + 1, n, 10), np.float32)       # row i: before reverse step i (0 = noise); row T: finished image
    for b0 in range(0, n, batch):
        nb = min(batch, n - b0)
        x = torch.randn(nb, 1, 28, 28, device=DEVICE, generator=gen)
        for i, ts in enumerate(reversed(range(T_))):
            t = torch.full((nb,), ts, device=DEVICE, dtype=torch.long)
            L_[i, b0:b0 + nb] = clf_old(x, t).float().cpu().numpy()
            mean, var = p_mean_var(x, t, CFG["clip_x0"])
            x = mean + var.sqrt() * torch.randn(x.shape, device=DEVICE, generator=gen) if ts > 0 else mean
        L_[T_, b0:b0 + nb] = clf_old(x, torch.zeros(nb, device=DEVICE, dtype=torch.long)).float().cpu().numpy()
        print(f"  batch {b0 // batch + 1}: done")
    return L_

if "L_loop" not in globals():
    _t0 = time.time()
    L_loop = logits_along_paths(2000)
    print(f"sampling: {(time.time() - _t0) / 60:.1f} min")

# --- analysis ---
T = sched.T
ts_row = np.r_[np.arange(T - 1, -1, -1), 0]           # diffusion time t of each row
tau_row = tau[(ts_row * NB) // T]

def _softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)

final = L_loop[T].argmax(1)                           # class of the finished image, as data_label in cell B
ar = np.arange(len(final))
P_loop = {"old classifier": _softmax(L_loop.astype(np.float64)),
          "calibrated classifier": _softmax(L_loop.astype(np.float64) / tau_row[:, None, None])}

steps = np.arange(T + 1)
show = [0, 50, 100, 150, 200, 250, 280, T]
idx = np.random.default_rng(3).choice(len(final), 25, replace=False)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
for ax, (name, Pn) in zip(axes, P_loop.items()):
    pf = Pn[:, ar, final]
    solid, dashed = pf.mean(1), (Pn ** 2).sum(-1).mean(1)
    for j in idx:
        ax.plot(steps, pf[:, j], color="#b8b8b8", lw=0.6)
    ax.plot(steps, solid, color="#2f6fd6", lw=2.2, label="average pi of the class the path ends in")
    ax.plot(steps, dashed, color="k", ls="--", lw=1.4, label=r"must equal it if pi is honest: average $\sum_c \pi_c^2$")
    ax.set_title(name)
    ax.set_xlabel(f"reverse step (0 = noise, {T} = image)")
    drop = np.maximum.accumulate(solid) - solid
    k = int(drop.argmax()); peak = int(solid[:k + 1].argmax()); g = int(np.abs(solid - dashed).argmax())
    print(f"\n{name}")
    print("  step:          " + " ".join(f"{s:6d}" for s in show))
    print("  average pi:    " + " ".join(f"{solid[s]:6.2f}" for s in show))
    print("  honest value:  " + " ".join(f"{dashed[s]:6.2f}" for s in show))
    print(f"  largest drop of the average: {solid[peak]:.2f} at step {peak} -> {solid[k]:.2f} at step {k}"
          f"  (an honest pi cannot drop)")
    print(f"  largest gap to the honest value: {solid[g] - dashed[g]:+.2f} at step {g}"
          f"  (minus = overconfident, plus = underconfident)")
axes[0].set_ylabel(r"$\pi$ of the final class")
axes[0].legend(frameon=False, fontsize=8, loc="lower right")
plt.tight_layout()
plt.savefig(OUT / "pi_final_loop.png", dpi=160)
plt.show()
