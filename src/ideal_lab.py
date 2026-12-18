# === Ideal-model lab, shared by experiments 1 and 2 ===
# Exact-score diffusion: images in [-1, 1] -> top-D PCA scores -> each digit = mixture of K Gaussians.
# Noised marginals of a Gaussian mixture are again mixtures, so the score and the class posterior
# pi_c(x, t) = p_t(c | x) are exact for the mixture. The sampler uses finite steps.
import os, gzip, time, json
from pathlib import Path
import numpy as np
from scipy import stats
from sklearn.cluster import KMeans

try:
    OUT
except NameError:
    OUT = Path("./meander_runs"); OUT.mkdir(parents=True, exist_ok=True)

_LAB = {}


def _load_images():
    try:                                    # the notebook's own MNIST
        X = train_ds.data.numpy().reshape(-1, 784).astype(np.float64)
        Y = np.asarray(train_ds.targets).astype(int)
        return X, Y, type(train_ds).__name__
    except NameError:
        pass
    try:                                    # fresh download
        from torchvision import datasets
        ds = datasets.MNIST("./data", train=True, download=True)
        return ds.data.numpy().reshape(-1, 784).astype(np.float64), ds.targets.numpy().astype(int), "MNIST"
    except ImportError:                     # raw files (local test)
        raw = os.environ.get("MNIST_RAW", "./data/MNIST/raw")
        with gzip.open(os.path.join(raw, "train-images-idx3-ubyte.gz")) as f:
            X = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 784).astype(np.float64)
        with gzip.open(os.path.join(raw, "train-labels-idx1-ubyte.gz")) as f:
            Y = np.frombuffer(f.read(), np.uint8, offset=8).astype(int)
        return X, Y, "MNIST"


def _pca():
    if "Z" not in _LAB:
        X, Y, name = _load_images()
        X = X / 255.0 * 2 - 1
        mu = X.mean(0)
        _, _, Vt = np.linalg.svd(X - mu, full_matrices=False)
        _LAB.update(Z=(X - mu) @ Vt[:64].T, Y=Y, name=name)
    return _LAB["Z"], _LAB["Y"], _LAB["name"]


def make_betas(schedule, T):
    if schedule == "linear":    # Lab 3 linear schedule, rescaled so that every T is the same VP SDE
        return np.linspace(1e-4, 0.02, T) * 1000.0 / T
    if schedule == "cosine":    # Nichol & Dhariwal, clipped as in Lab 3
        s = 0.008
        f = np.cos((np.arange(T + 1) / T + s) / (1 + s) * np.pi / 2) ** 2
        ab = f / f[0]
        return np.clip(1 - ab[1:] / ab[:-1], 1e-6, 0.999)
    raise ValueError(schedule)


class Gen:
    """One generator = data mixture (D, K) + noise schedule + number of steps T."""

    def __init__(self, D=40, K=4, schedule="linear", T=1000):
        Z, Y, name = _pca()
        key = ("mix", D, K)
        if key not in _LAB:
            Zd = Z[:, :D]
            means, Us, lams, logw, cls = [], [], [], [], []
            for c in range(10):
                Zc = Zd[Y == c]
                lab = KMeans(K, n_init=4, random_state=0).fit(Zc).labels_ if K > 1 else np.zeros(len(Zc), int)
                for k in range(K):
                    Zk = Zc[lab == k]
                    lam, U = np.linalg.eigh(np.cov(Zk.T) + 1e-2 * np.eye(D))
                    means.append(Zk.mean(0)); Us.append(U); lams.append(lam)
                    logw.append(np.log(len(Zk) / len(Zd))); cls.append(c)
            _LAB[key] = [np.array(a) for a in (means, Us, lams, logw, cls)]
        self.means, self.Us, self.lams, self.logw, self.cls = _LAB[key]
        self.M, self.D, self.T = len(self.cls), D, T
        self.Ucat = np.concatenate(list(self.Us), axis=1)
        self.UcatT = self.Ucat.T.copy()
        self.muU = np.einsum("md,mde->me", self.means, self.Us)
        self.cls_idx = [np.where(self.cls == c)[0] for c in range(10)]
        self.UsT = [self.Us[i].transpose(0, 2, 1) for i in self.cls_idx]
        self.betas = make_betas(schedule, T)
        self.alphas = 1 - self.betas
        self.abar = np.cumprod(self.alphas)
        self.name = f"D={D}, K={K}, {schedule}, T={T}"

    def model(self, x, t):
        """exact score (N, D), class posterior pi (N, 10), class-conditional scores (10, N, D)."""
        a = self.abar[t]; N = len(x); M, D = self.M, self.D
        v = a * self.lams + (1 - a)
        P = (x @ self.Ucat).reshape(N, M, D) - np.sqrt(a) * self.muU
        L = -0.5 * np.log(v).sum(1) - 0.5 * (P ** 2 / v).sum(2) + self.logw
        L -= L.max(1, keepdims=True)
        r = np.exp(L); r /= r.sum(1, keepdims=True)
        W = P / v
        score = -((r[:, :, None] * W).reshape(N, -1) @ self.UcatT)
        pi = np.stack([r[:, i].sum(1) for i in self.cls_idx], 1)
        sc = np.empty((10, N, D))
        for c, idx in enumerate(self.cls_idx):
            rc = r[:, idx] / np.maximum(pi[:, [c]], 1e-300)
            sc[c] = -np.einsum("nkd,kde->ne", W[:, idx, :] * rc[:, :, None], self.UsT[c])
        return score, pi, sc


# ---------- helpers: honest pi and deliberately spoiled versions ----------
# a helper maps (pi, g = grad log pi, x, step) -> (pi~, grad log pi~); g has shape (10, N, D)
def helper_honest():
    return lambda pi, g, x, step: (pi, g)


def helper_sharpen(gamma_of_step):
    """pi~ = softmax(gamma * log pi): gamma > 1 overconfident, gamma < 1 underconfident."""
    def h(pi, g, x, step):
        gm = gamma_of_step(step)
        if gm == 1.0:
            return pi, g
        lp = gm * np.log(np.maximum(pi, 1e-300)); lp -= lp.max(1, keepdims=True)
        pt = np.exp(lp); pt /= pt.sum(1, keepdims=True)
        gbar = np.einsum("nk,knd->nd", pt, g)
        return pt, gm * (g - gbar[None])
    return h


def helper_wiggle(eps, k, D, seed=0):
    """log pi~ = log pi + eps*sin(k u_c.x + phase): values move by ~eps, gradients by ~eps*k."""
    rg = np.random.default_rng(seed)
    U = rg.standard_normal((10, D)); U /= np.linalg.norm(U, axis=1, keepdims=True)
    ph = rg.uniform(0, 2 * np.pi, 10)

    def h(pi, g, x, step):
        arg = k * (x @ U.T) + ph
        lp = np.log(np.maximum(pi, 1e-300)) + eps * np.sin(arg); lp -= lp.max(1, keepdims=True)
        pt = np.exp(lp); pt /= pt.sum(1, keepdims=True)
        gl = g + (eps * k * np.cos(arg)).T[:, :, None] * U[:, None, :]
        gbar = np.einsum("nk,knd->nd", pt, gl)
        return pt, gl - gbar[None]
    return h


# ---------- sampler ----------
def sample(G, N, w=0.0, target=None, seed=1, helpers=None, natural=False, keep_x=False):
    """Ancestral DDPM with the exact score. Guidance with weight w uses grad log pi~_target of the FIRST helper.
    For every helper: PI (T, N, 10) = pi~ before each step, Q = its clock beta*|grad pi~|^2,
    pend = pi~ of the finished sample; NAT = pi~ at the same step without the push (natural=True, w>0).
    final = class of the finished sample by the exact posterior (the outcome)."""
    helpers = helpers or {"honest": helper_honest()}
    rg = np.random.default_rng(seed)
    T, D = G.T, G.D
    ar = np.arange(N)
    x = rg.standard_normal((N, D))
    rec = {k: {"PI": np.empty((T, N, 10), np.float32), "Q": np.empty((T, N, 10), np.float32)} for k in helpers}
    if natural and w:
        for k in helpers:
            rec[k]["NAT"] = np.empty((T, N, 10), np.float32)
    X = np.empty((T, N, D), np.float32) if keep_x else None
    guide = next(iter(helpers))
    score, pi, sc = G.model(x, T - 1)
    for i, t in enumerate(range(T - 1, -1, -1)):
        g = sc - score[None]
        gt_guide = None
        for k, h in helpers.items():
            pt, gt = h(pi, g, x, i)
            rec[k]["PI"][i] = pt
            rec[k]["Q"][i] = (G.betas[t] * ((pt.T[:, :, None] * gt) ** 2).sum(2)).T
            if k == guide:
                gt_guide = gt
        if keep_x:
            X[i] = x
        z = rg.standard_normal(x.shape) if t > 0 else np.zeros_like(x)
        base = (x + G.betas[t] * score) / np.sqrt(G.alphas[t]) + np.sqrt(G.betas[t]) * z
        tn = max(t - 1, 0)
        if w:
            x = base + (w * G.betas[t] / np.sqrt(G.alphas[t])) * gt_guide[target, ar]
            if natural:
                sb, pb, scb = G.model(base, tn)
                for k, h in helpers.items():
                    rec[k]["NAT"][i] = h(pb, scb - sb[None], base, i + 1)[0]
        else:
            x = base
        score, pi, sc = G.model(x, tn)
    g = sc - score[None]
    for k, h in helpers.items():
        rec[k]["pend"] = h(pi, g, x, T)[0].astype(np.float32)
    return rec, pi.argmax(1), X


def s_fun(y, w):
    """scale function of BES(2w+1) written for pi: s(y) = y^(1-2w)/(1-2w); w = 0 gives s(y) = y."""
    y = np.asarray(y, np.float64)
    if abs(w - 0.5) < 1e-9:
        return np.log(y)
    return y ** (1 - 2 * w) / (1 - 2 * w)


def stopped_u(path, w, b):
    """path (S, n) of pi for one class per column. Stop at the first hit of level b; m = min up to then.
    u = P(min > m) = (s(x)-s(m))/(s(b)-s(m)); Uniform(0,1) if the law holds. NaN = never reached b."""
    x = path[0]
    hit = path >= b
    has = hit.any(0) & (x < b)
    tau = np.argmax(hit, 0)
    cm = np.minimum.accumulate(path, 0)
    M = np.clip(cm[tau, np.arange(path.shape[1])], 1e-30, None)
    u = (s_fun(x, w) - s_fun(M, w)) / (s_fun(b, w) - s_fun(M, w))
    return np.where(has, u, np.nan)


print("ideal lab ready")
