# === Cell E. Honest look at the samples: old vs calibrated classifier ===
# Two references: real test images, and the model's OWN images of each class
# (generate WITHOUT guidance, keep what came out as the class = what honest guidance at w = 1 should give).
# An independent judge (a separate CNN trained on clean images, never used for guidance) decides the class
# and gives the features for the distances. Same starting noise for all guided runs.
import time
from scipy import linalg as sla
t0_ = time.time()
SHOW_CLASS, N_OWN, N_G, WS = 7, 4000, 500, [1.0, 2.0, 4.0]
rng = np.random.default_rng(0)

# --- the two guiding classifiers: old, and calibrated (temperatures saved by cell C) ---
if "clf_data" not in globals():
    clf_data = clf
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

# --- independent judge: a different small CNN trained on clean images ---
class Judge(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Flatten(), nn.Linear(64 * 7 * 7, 64), nn.ReLU())
        self.head = nn.Linear(64, 10)
    def forward(self, x):
        return self.head(self.f(x))
judge = Judge().to(DEVICE)
jpath = OUT / "judge_cnn.pt"
if jpath.exists():
    judge.load_state_dict(torch.load(jpath, map_location=DEVICE, weights_only=True))
else:
    opt_j = torch.optim.Adam(judge.parameters(), lr=1e-3)
    for ep in range(3):
        judge.train()
        for xb, yb in train_loader:
            loss = F.cross_entropy(judge(xb.to(DEVICE)), yb.to(DEVICE))
            opt_j.zero_grad(); loss.backward(); opt_j.step()
    torch.save(judge.state_dict(), jpath)
judge.eval()

@torch.no_grad()
def judge_eval(X):
    feats, labels = [], []
    for i in range(0, len(X), 1000):
        f = judge.f(X[i:i + 1000].to(DEVICE).float())
        feats.append(f.cpu()); labels.append(judge.head(f).argmax(1).cpu())
    return torch.cat(feats).double().numpy(), torch.cat(labels).numpy()

@torch.no_grad()
def self_label(X):                       # the guiding classifier judging its own work (t = 0)
    out = []
    for i in range(0, len(X), 1000):
        xb = X[i:i + 1000].to(DEVICE).float()
        out.append(clf_data(xb, torch.zeros(len(xb), device=DEVICE, dtype=torch.long)).argmax(1).cpu())
    return torch.cat(out).numpy()

Xte, Yte = [], []
for xb, yb in test_loader:
    Xte.append(xb); Yte.append(yb)
Xte, Yte = torch.cat(Xte), torch.cat(Yte).numpy()
F_te, L_te = judge_eval(Xte)
print(f"judge accuracy on real test images: {(L_te == Yte).mean():.3f}")

# --- sampler: w = 0 is plain generation; guidance pushes along grad log p(target | x_t) ---
def gen_samples(n, w, target, clf_g, seed, batch=250):
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    out = []
    for b0 in range(0, n, batch):
        nb = min(batch, n - b0); ar = torch.arange(nb, device=DEVICE)
        tg = torch.as_tensor(np.asarray(target[b0:b0 + nb]), device=DEVICE)
        x = torch.randn(nb, 1, 28, 28, device=DEVICE, generator=gen)
        for ts in reversed(range(sched.T)):
            t = torch.full((nb,), ts, device=DEVICE, dtype=torch.long)
            with torch.no_grad():
                mean, var = p_mean_var(x, t, CFG["clip_x0"])
            if w > 0:
                xg = x.detach().requires_grad_(True)
                with torch.enable_grad():
                    lp = F.log_softmax(clf_g(xg, t), 1)[ar, tg].sum()
                    g = torch.autograd.grad(lp, xg)[0]
                mean = mean + w * var * g
            with torch.no_grad():
                x = mean + var.sqrt() * torch.randn(x.shape, device=DEVICE, generator=gen) if ts > 0 else mean
        out.append(x.detach().clamp(-1, 1).cpu())
    return torch.cat(out)

X_own = gen_samples(N_OWN, 0.0, np.zeros(N_OWN, dtype=int), clf_data, seed=777)
F_own, L_own = judge_eval(X_own)
print("model's own images per class (judge):", np.bincount(L_own, minlength=10))
@torch.no_grad()
def judge_conf(X):
    return torch.cat([F.softmax(judge(X[i:i + 1000].to(DEVICE).float()), 1).max(1).values.cpu()
                      for i in range(0, len(X), 1000)]).numpy()
rec_real, rec_own = float((judge_conf(Xte) >= 0.9).mean()), float((judge_conf(X_own) >= 0.9).mean())
print(f"how well the model draws: the judge is sure (>= 0.9) on {rec_real:.0%} of real images "
      f"and on {rec_own:.0%} of the model's own images")
tgt = np.arange(N_G) % 10
runs_E = {}
for name, clf_g in [("old", clf_data), ("calibrated", clf_cal)]:
    for w in WS:
        X = gen_samples(N_G, w, tgt, clf_g, seed=900)          # same starting noise for every guided run
        runs_E[(name, w)] = (X,) + judge_eval(X)
        print(f"  {name} w={w:g}: done")

# --- metrics ---
def frechet(A, B, eps=1e-6):
    I = np.eye(A.shape[1])
    S1, S2 = np.cov(A, rowvar=False) + eps * I, np.cov(B, rowvar=False) + eps * I     # eps: some judge features are always 0
    cs = sla.sqrtm(S1 @ S2)
    cs = cs.real if np.iscomplexobj(cs) else cs
    return float(((A.mean(0) - B.mean(0)) ** 2).sum() + np.trace(S1 + S2 - 2 * cs))
def balanced(labels, per, exclude=()):
    idx = []
    for c in range(10):
        cand = np.setdiff1d(np.where(labels == c)[0], exclude)
        idx.append(rng.choice(cand, size=min(per, len(cand)), replace=False))
    return np.concatenate(idx)
def mean_pdist(Fc):
    if len(Fc) < 5:
        return np.nan
    d = np.sqrt(((Fc[:, None, :] - Fc[None, :, :]) ** 2).sum(-1))
    return d[np.triu_indices(len(Fc), 1)].mean()
per = N_G // 10
own_a = balanced(L_own, per); own_b = balanced(L_own, per, exclude=own_a)
te_a = balanced(Yte, per); te_b = balanced(Yte, per, exclude=te_a)
own_div = np.array([mean_pdist(F_own[own_a][L_own[own_a] == c]) for c in range(10)])
def diversity(Fx, Lx, Tx):
    return float(np.nanmean([mean_pdist(Fx[(Tx == c) & (Lx == c)]) / own_div[c] for c in range(10)]))

res_E = {"recognizable_real": rec_real, "recognizable_own": rec_own,
         "floor_own_vs_own": frechet(F_own[own_a], F_own[own_b]),
         "floor_real_vs_real": frechet(F_te[te_a], F_te[te_b]),
         "own_vs_real": frechet(F_own[own_a], F_te[te_a]),
         "real_diversity_vs_own": diversity(F_te[te_a], Yte[te_a], Yte[te_a]),
         "runs": {}}
print(f"\n{'':22s}{'acc (judge)':>12s}{'acc (self)':>12s}{'FD to own':>11s}{'FD to real':>12s}{'diversity/own':>15s}")
print(f"{'real test':22s}{'':>12s}{'':>12s}{res_E['own_vs_real']:11.1f}{res_E['floor_real_vs_real']:12.1f}{res_E['real_diversity_vs_own']:15.2f}")
print(f"{'model own (kept)':22s}{'':>12s}{'':>12s}{res_E['floor_own_vs_own']:11.1f}{res_E['own_vs_real']:12.1f}{1.0:15.2f}")
for (name, w), (X, Fx, Lx) in runs_E.items():
    r = {"acc_judge": float((Lx == tgt).mean()), "acc_self": float((self_label(X) == tgt).mean()),
         "fd_own": frechet(Fx, F_own[own_a]), "fd_real": frechet(Fx, F_te[te_a]), "diversity": diversity(Fx, Lx, tgt)}
    res_E["runs"][f"{name}_w{w:g}"] = r
    print(f"{name + ', w=' + format(w, 'g'):22s}{r['acc_judge']:12.2f}{r['acc_self']:12.2f}{r['fd_own']:11.1f}{r['fd_real']:12.1f}{r['diversity']:15.2f}")
json.dump(res_E, open(OUT / "results_honest.json", "w"), indent=1)

# --- picture 1: one class, rows = sources, guided rows share the starting noise column by column ---
k = 12
rows = [("real", Xte[np.where(Yte == SHOW_CLASS)[0][:k]], None),
        ("model's own", X_own[rng.choice(np.where(L_own == SHOW_CLASS)[0], k, replace=False)], None)]
for w in [2.0, 4.0]:
    for name in ["old", "calibrated"]:
        X, Fx, Lx = runs_E[(name, w)]
        ids = np.where(tgt == SHOW_CLASS)[0][:k]
        rows.append((f"{name}, w={w:g}", X[ids], Lx[ids] != SHOW_CLASS))
fig, axes = plt.subplots(len(rows), k, figsize=(k * 0.9, len(rows) * 1.0))
for r, (label, imgs, wrong) in enumerate(rows):
    for j in range(k):
        ax = axes[r, j]; ax.axis("off")
        ax.imshow(imgs[j, 0].numpy(), cmap="gray", vmin=-1, vmax=1)
        if wrong is not None and wrong[j]:
            ax.add_patch(plt.Rectangle((-0.5, -0.5), 28, 28, fill=False, edgecolor="red", lw=2.5))
    axes[r, 0].text(-4, 14, label, ha="right", va="center", fontsize=9, clip_on=False)
cname = getattr(test_loader.dataset, "classes", [str(c) for c in range(10)])[SHOW_CLASS]
fig.suptitle(f"class {SHOW_CLASS} ({cname}): red frame = the independent judge says it is NOT this class", fontsize=10)
plt.tight_layout(); plt.savefig(OUT / "honest_grid.png", dpi=160, bbox_inches="tight"); plt.show()

# --- picture 2: trade-off at equal accuracy ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for name, col in [("old", "#9a9a9a"), ("calibrated", "#1f3f9a")]:
    acc = [res_E["runs"][f"{name}_w{w:g}"]["acc_judge"] for w in WS]
    fd = [res_E["runs"][f"{name}_w{w:g}"]["fd_own"] for w in WS]
    dv = [res_E["runs"][f"{name}_w{w:g}"]["diversity"] for w in WS]
    for ax, ys in zip(axes, [fd, dv]):
        ax.plot(acc, ys, "o-", color=col, label=name)
        for a, y, w in zip(acc, ys, WS):
            ax.annotate(f"w={w:g}", (a, y), textcoords="offset points", xytext=(5, 5), fontsize=8, color=col)
axes[0].axhline(res_E["floor_own_vs_own"], ls="--", color="k", lw=0.8, label="noise floor (own vs own)")
axes[1].axhline(1.0, ls="--", color="k", lw=0.8, label="as diverse as the model's own")
axes[0].set_ylabel("distance to the model's own images (FD, judge features)")
axes[1].set_ylabel("diversity within class / model's own")
for ax in axes:
    ax.set_xlabel("share of the target class (independent judge)"); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUT / "honest_tradeoff.png", dpi=160); plt.show()
print(f"time: {(time.time() - t0_) / 60:.1f} min")
