# === Real price of one guided step on this GPU: denoiser call, classifier forward, classifier value + gradient ===
# Needs the trained notebook (net, clf or clf_cal, DEVICE). Prints the ratios that cell_exp2c_union.py assumes
# (C_F = forward, C_G = value + gradient) and the resulting compute ratio union / Bessel drift under guidance.
import time
import torch

clf_t = globals().get("clf_cal") or clf


def timeit(fn, reps=30):
    for _ in range(3):
        fn()
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    s = time.time()
    for _ in range(reps):
        fn()
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    return (time.time() - s) / reps


xb = torch.randn(250, 1, 28, 28, device=DEVICE)
tb = torch.full((250,), 100, device=DEVICE, dtype=torch.long)


def value_and_grad():
    x = xb.clone().requires_grad_(True)
    lp = torch.log_softmax(clf_t(x, tb), 1)[:, 0].sum()
    torch.autograd.grad(lp, x)


with torch.no_grad():
    t_den = timeit(lambda: net(xb, tb))
    t_fwd = timeit(lambda: clf_t(xb, tb))
t_grd = timeit(value_and_grad)
C_F_real, C_G_real = t_fwd / t_den, t_grd / t_den
print(f"classifier forward = {C_F_real:.3f} denoiser calls; value + gradient = {C_G_real:.3f} denoiser calls")
print(f"per guided step: Bessel drift costs {1 + C_G_real:.3f}, the union {1 + C_G_real + C_F_real:.3f} denoiser calls;"
      f" union / Bessel drift = {(1 + C_G_real + C_F_real) / (1 + C_G_real):.3f}")
