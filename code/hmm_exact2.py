"""Exact (quadrature) miscoverage of split conformal prediction for a finite-state hidden Markov
model with conditionally independent emissions.

Hidden chain H_t: transition matrix T (K states), stationary start pi.
Emission given H_t = s: S_t = mu_s + sig_s * max(Z1, Z2), (Z1, Z2) standard bivariate normal, corr r.
Calibration S_1..S_n, test S_{n+g}. l = floor(alpha (n+1)).
   fail_g = P(#{i<=n : S_i >= S_{n+g}} <= l-1)           (test dependent, gap g)
   fail_ind = same with an independent stationary test     (= E[W_n] in the uniform scale)
For a fixed threshold v the count C_n(v) is propagated jointly with the hidden state (forward DP),
vectorised over the quadrature nodes in v (composite Gauss-Legendre, refined near q_alpha).
Also returns the boundary sums
   Sigma_f = sum_{k>=1} [P(S_k > q | S_0 = q) - alpha],  Sigma_b = sum_{k>=1} [P(S_{-k} > q | S_0 = q) - alpha]
in closed form via the fundamental matrix.
"""
import argparse, json, time
import numpy as np
from scipy.special import ndtr
from scipy.optimize import brentq

GL_X, GL_W = np.polynomial.legendre.leggauss(64)


def Phi2_diag(x, r):
    """P(Z1 <= x, Z2 <= x) for a standard bivariate normal with correlation r (vectorised)."""
    x = np.atleast_1d(np.asarray(x, float))
    out = np.empty_like(x)
    c = np.sqrt((1 - r) / (1 + r))
    # P(max <= x) = int_{-inf}^{x} 2 phi(z) Phi(z c) dz  (density of the max)
    for i, xi in enumerate(x):
        lo = min(xi, -12.0) - 0.0
        lo = -12.0
        if xi <= lo:
            out[i] = 0.0
            continue
        z = 0.5 * (xi - lo) * GL_X + 0.5 * (xi + lo)
        f = 2 * np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi) * ndtr(z * c)
        out[i] = 0.5 * (xi - lo) * (GL_W * f).sum()
    return out


class Model:
    def __init__(self, T, mu, sig, r):
        self.T = np.asarray(T, float)
        K = self.T.shape[0]
        w, V = np.linalg.eig(self.T.T)
        p = np.real(V[:, np.argmin(abs(w - 1))]); self.pi = p / p.sum()
        self.mu, self.sig, self.r = np.asarray(mu, float), np.asarray(sig, float), r
        self.K = K

    def surv(self, v):  # (len(v), K): P(S > v | state)
        v = np.atleast_1d(v)
        out = np.empty((len(v), self.K))
        for s in range(self.K):
            out[:, s] = 1 - Phi2_diag((v - self.mu[s]) / self.sig[s], self.r)
        return np.clip(out, 0, 1)

    def dens(self, v):  # (len(v), K)
        v = np.atleast_1d(v)
        c = np.sqrt((1 - self.r) / (1 + self.r))
        out = np.empty((len(v), self.K))
        for s in range(self.K):
            z = (v - self.mu[s]) / self.sig[s]
            out[:, s] = 2 * np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi) * ndtr(z * c) / self.sig[s]
        return out

    def quantile(self, alpha):
        f = lambda v: float(self.surv(np.array([v]))[0] @ self.pi) - alpha
        return brentq(f, -30, 60, xtol=1e-14)

    def sigmas(self, alpha):
        q = self.quantile(alpha)
        a = self.surv(np.array([q]))[0]
        g = self.dens(np.array([q]))[0]
        post = self.pi * g / (self.pi * g).sum()
        Pi = np.outer(np.ones(self.K), self.pi)
        Z = np.linalg.inv(np.eye(self.K) - (self.T - Pi)) - np.eye(self.K)  # sum_{k>=1} (T^k - Pi)
        Sf = float(post @ Z @ a)
        Trev = (self.T.T * self.pi[None, :]) / self.pi[:, None]  # time reversal
        Zr = np.linalg.inv(np.eye(self.K) - (Trev - Pi)) - np.eye(self.K)
        Sb = float(post @ Zr @ a)
        return q, Sf, Sb


def nodes(q, width, lo, hi, npan_core=200, npan_tail=60, m=12):
    """composite Gauss-Legendre: fine panels on [q-width, q+width], coarser outside."""
    x, w = np.polynomial.legendre.leggauss(m)
    edges = np.concatenate([np.linspace(lo, q - width, npan_tail + 1)[:-1],
                            np.linspace(q - width, q + width, npan_core + 1),
                            np.linspace(q + width, hi, npan_tail + 1)[1:]])
    V, W = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        V.append(0.5 * (b - a) * x + 0.5 * (b + a)); W.append(0.5 * (b - a) * w)
    return np.concatenate(V), np.concatenate(W)


def fail_exact(M, n, alpha, gaps, refine=1):
    l = int(np.floor(alpha * (n + 1)))
    q = M.quantile(alpha)
    # transition width in v ~ several sd of the empirical quantile
    fq = float(M.dens(np.array([q]))[0] @ M.pi)
    width = 12 * np.sqrt(alpha * (1 - alpha) * 50 / n) / fq
    lo = M.quantile(1 - 1e-12) - 1.0
    hi = M.quantile(alpha * 1e-6) + 1.0
    width = min(width, 0.9 * (q - lo), 0.9 * (hi - q))
    v, wq = nodes(q, width, lo, hi, npan_core=200 * refine, npan_tail=60 * refine)
    w = M.surv(v)                     # P(S > v | s) == P(S >= v | s)
    d = M.dens(v)
    K = M.K
    A = np.zeros((len(v), l, K))      # A[v, c, s] = P(C_t(v) = c, H_t = s), c < l
    A[:, 0, :] = M.pi[None, :] * (1 - w)
    if l > 1:
        A[:, 1, :] = M.pi[None, :] * w
    for t in range(n - 1):
        B = A @ M.T
        A = B * (1 - w)[:, None, :]
        A[:, 1:, :] += B[:, :-1, :] * w[:, None, :]
    G = A.sum(1)                      # (V, K): P(C_n(v) <= l-1, H_n = s)
    out = {"n": n, "alpha": alpha, "l": l, "p": l / (n + 1), "nodes": int(len(v))}
    # independent stationary test
    Pc = G.sum(1)
    out["fail_ind"] = float((Pc[:, None] * d * M.pi[None, :] * wq[:, None]).sum())
    for g in gaps:
        Tg = np.linalg.matrix_power(M.T, g)
        Gg = G @ Tg                   # P(C_n(v) <= l-1, H_{n+g} = s)
        out[f"fail_g{g}"] = float((Gg * d * wq[:, None]).sum())
    # quadrature mass check: integral of the test density over the node range
    out["mass"] = float((d * M.pi[None, :] * wq[:, None]).sum())
    return out


def build(name, prm):
    if name == "msw":
        p = prm["p"]
        return Model([[p, 1 - p], [1 - p, p]], [0, 0], prm.get("sig", [1, 3]), prm.get("r", 0.5))
    if name == "cyc":  # non-reversible 3-state cycle: stay eps, move forward 1-eps
        e = prm["eps"]
        C = np.roll(np.eye(3), 1, axis=1)
        T = e * np.eye(3) + (1 - e) * C
        if prm.get("reverse"):
            T = T.T
        return Model(T, prm.get("mu", [0, 1, 2]), prm.get("sig", [1, 1, 1]), prm.get("r", 0.5))
    raise ValueError(name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="msw")
    ap.add_argument("--prm", default='{"p":0.99}')
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--alphas", default="0.05,0.01")
    ap.add_argument("--gaps", default="1,50,100000")
    ap.add_argument("--refine", type=int, default=1)
    a = ap.parse_args()
    prm = json.loads(a.prm)
    M = build(a.model, prm)
    gaps = [int(x) for x in a.gaps.split(",")]
    for al in [float(x) for x in a.alphas.split(",")]:
        t0 = time.time()
        q, Sf, Sb = M.sigmas(al)
        o = fail_exact(M, a.n, al, gaps, a.refine)
        o.update({"model": a.model, "prm": prm, "q": q, "Sigma_f": Sf, "Sigma_b": Sb, "refine": a.refine,
                  "secs": round(time.time() - t0, 1)})
        for g in gaps:
            o[f"n_excess_g{g}"] = a.n * (o[f"fail_g{g}"] - o["p"])
        o["n_excess_ind"] = a.n * (o["fail_ind"] - o["p"])
        print(json.dumps(o), flush=True)
