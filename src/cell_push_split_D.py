# === Cell D. Separating the guidance shift from the unguided update (calibrated classifier) ===
# Part 1. Split every guided step into two parts, with the same noise:
#   push part    = pi(after the step WITH the push) - pi(after the same step WITHOUT the push)
#   natural part = pi(after the step WITHOUT the push) - pi(before the step)
#   Theory with an honest pi: push part = w, natural part = 0 (units of the Bessel signature).
# Part 2. Stop guiding at step t and finish the picture without guidance.
#   An honest pi comes true: final share of the class = pi at the stop, and its mean stays flat.
clf = clf_cal
T = sched.T
N_D, BR = 600, [200, 100]
bins_d = np.array([0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.97])
mid_d = np.sqrt(bins_d[:-1] * bins_d[1:])

@torch.no_grad()
def probs_at(x, ts):
    return F.softmax(clf(x, torch.full((len(x),), ts, device=DEVICE, dtype=torch.long)), 1)

def guided_split(n, w, target, seed, batch=300):
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    P, PUSH, NAT, Q = [], [], [], []           # pi before the step, push part, natural part, dA / pi
    saved = {b: [] for b in BR}
    for b0 in range(0, n, batch):
        nb = min(batch, n - b0); ar = torch.arange(nb, device=DEVICE)
        tg = torch.as_tensor(np.asarray(target[b0:b0 + nb]), device=DEVICE)
        x = torch.randn(nb, 1, 28, 28, device=DEVICE, generator=gen)
        for ts in range(T - 1, 0, -1):
            if ts in saved:
                saved[ts].append(x.clone())
            t = torch.full((nb,), ts, device=DEVICE, dtype=torch.long)
            probs, grads = probs_and_grads(x, t)
            with torch.no_grad():
                mean, var = p_mean_var(x, t, CFG["clip_x0"])
                p = probs[ar, tg].clamp_min(1e-12)
                g = grads[ar, tg]
                z = torch.randn(x.shape, device=DEVICE, generator=gen)
                x_no = mean + var.sqrt() * z                          # the same step without the push
                x_new = x_no + w * var * g / p.view(-1, 1, 1, 1)      # with the push
                p_no, p_new = probs_at(x_no, ts - 1)[ar, tg], probs_at(x_new, ts - 1)[ar, tg]
                P.append(p.cpu()); PUSH.append((p_new - p_no).cpu()); NAT.append((p_no - p).cpu())
                Q.append((var.view(-1) * g.pow(2).sum((1, 2, 3)) / p).cpu())
                x = x_new
        print(f"  w={w:g} batch {b0 // batch + 1}: done")
    cat = lambda L: torch.cat(L).double().numpy()
    return cat(P), cat(PUSH), cat(NAT), cat(Q), {b: torch.cat(v) for b, v in saved.items()}

@torch.no_grad()
def natural_to_branches(n, seed, batch=300):
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    saved = {b: [] for b in BR}
    for b0 in range(0, n, batch):
        nb = min(batch, n - b0)
        x = torch.randn(nb, 1, 28, 28, device=DEVICE, generator=gen)
        for ts in range(T - 1, min(BR) - 1, -1):
            if ts in saved:
                saved[ts].append(x.clone())
            mean, var = p_mean_var(x, torch.full((nb,), ts, device=DEVICE, dtype=torch.long), CFG["clip_x0"])
            x = mean + var.sqrt() * torch.randn(x.shape, device=DEVICE, generator=gen)
    return {b: torch.cat(v) for b, v in saved.items()}

@torch.no_grad()
def finish_free(x, t_start, c, seed, batch=300):
    # finish WITHOUT guidance from step t_start; returns pi_c along the way (t_start..0) and the final class
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    traj, finals = [], []
    for b0 in range(0, len(x), batch):
        xb, cb = x[b0:b0 + batch].clone(), c[b0:b0 + batch]
        ar = torch.arange(len(xb), device=DEVICE); tr = []
        for ts in range(t_start, -1, -1):
            tr.append(probs_at(xb, ts)[ar, cb])
            mean, var = p_mean_var(xb, torch.full((len(xb),), ts, device=DEVICE, dtype=torch.long), CFG["clip_x0"])
            xb = mean + var.sqrt() * torch.randn(xb.shape, device=DEVICE, generator=gen) if ts > 0 else mean
        traj.append(torch.stack(tr).cpu()); finals.append(xb.cpu())
    return torch.cat(traj, 1).numpy(), data_label(torch.cat(finals))

def by_bin(P, A, Q):
    out = []
    for lo, hi in zip(bins_d[:-1], bins_d[1:]):
        m = (P >= lo) & (P < hi)
        out.append(A[m].sum() / Q[m].sum() if m.sum() > 200 else np.nan)
    return np.array(out)

t0_ = time.time()
tgt_d = np.arange(N_D) % 10
split, stops = {}, {}
for w in [1.0, 2.0, 4.0]:
    P, PUSH, NAT, Q, saved = guided_split(N_D, w, tgt_d, seed=int(300 + w))
    split[w] = (P, PUSH, NAT, Q)
    c = torch.as_tensor(tgt_d, device=DEVICE)
    for b in BR:
        stops[(w, b)] = finish_free(saved[b], b, c, seed=int(500 + 10 * w + b)) + (tgt_d,)
nat = natural_to_branches(N_D, seed=299)
for b in BR:
    c = probs_at(nat[b], b).argmax(1)                         # the most likely class at the stop point
    stops[(0.0, b)] = finish_free(nat[b], b, c, seed=int(500 + b)) + (c.cpu().numpy(),)
clf = clf_data
print(f"time: {(time.time() - t0_) / 60:.1f} min")

res_d = {"split": {}, "stop": {}}
print("\nPart 1. Guided step = push part + natural part  (theory: push = w, natural = 0)")
print(f"{'':8s}{'push part':>11s}{'natural part':>14s}{'total':>8s}")
for w, (P, PUSH, NAT, Q) in split.items():
    mm = (P >= 0.02) & (P < 0.97)
    a, b_ = PUSH[mm].sum() / Q[mm].sum(), NAT[mm].sum() / Q[mm].sum()
    res_d["split"][f"w{w:g}"] = {"push": float(a), "natural": float(b_),
                                 "push_by_bin": by_bin(P, PUSH, Q).tolist(), "natural_by_bin": by_bin(P, NAT, Q).tolist()}
    print(f"{'w=' + format(w, 'g'):8s}{a:11.2f}{b_:14.2f}{a + b_:8.2f}")

print("\nPart 2. Stop guiding at step t, finish without guidance  (honest pi: pi at stop = final share)")
print(f"{'':14s}{'stop t':>7s}{'pi at stop':>12s}{'final share':>13s}")
for (w, b), (traj, fin, c) in sorted(stops.items(), key=lambda kv: (kv[0][0], -kv[0][1])):
    ps, sh = float(traj[0].mean()), float((fin == c).mean())
    res_d["stop"][f"w{w:g}_t{b}"] = {"pi_at_stop": ps, "final_share": sh}
    name = "no guidance" if w == 0 else f"w={w:g}"
    print(f"{name:14s}{b:7d}{ps:12.2f}{sh:13.2f}")
json.dump(res_d, open(OUT / "results_push_split.json", "w"), indent=1)

cols = {0.0: "gray", 1.0: "#8fb0e8", 2.0: "#4a78d0", 4.0: "#1f3f9a"}
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for w, (P, PUSH, NAT, Q) in split.items():
    axes[0].plot(mid_d, by_bin(P, PUSH, Q), "o-", color=cols[w], label=f"w={w:g}: push part")
    axes[0].plot(mid_d, by_bin(P, NAT, Q), "s--", color=cols[w], label=f"w={w:g}: natural part")
    axes[0].axhline(w, ls=":", lw=0.8, color=cols[w])
axes[0].axhline(0, color="k", lw=0.6)
axes[0].set_xscale("log"); axes[0].set_xlabel("confidence pi"); axes[0].set_ylabel("x pi, units of w")
axes[0].set_title("guided step = push + natural"); axes[0].legend(fontsize=7, ncol=2)
for (w, b), (traj, fin, c) in sorted(stops.items()):
    name = "no guidance" if w == 0 else f"w={w:g}"
    axes[1].plot(np.arange(b, -1, -1), traj.mean(1), color=cols[w], ls="-" if b == BR[0] else "--",
                 label=f"{name}, stop at t={b}")
axes[1].invert_xaxis(); axes[1].set_xlabel("step t (generation goes to the right)")
axes[1].set_ylabel("mean pi of the class"); axes[1].legend(fontsize=7)
axes[1].set_title("after the stop: flat = honest, falling = taken back")
plt.tight_layout(); plt.savefig(OUT / "push_split.png", dpi=160); plt.show()
