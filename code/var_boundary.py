"""Boundary terms c_k(alpha) = P(S_k > q | S_0 = q) - alpha for the Gaussian VAR(1)
X_t = phi X_{t-1} + sqrt(1-phi^2) e_t, Corr(e) = [[1,r],[r,1]], score S = max(X1, X2) (reversible chain).
Given S_0 = q: by symmetry X1 = q, X2 ~ N(rq, 1-r^2) truncated to (-inf, q].
Outputs c_k for k = 1..kmax and the finite-n second-order predictions
   n(R - l/(n+1)) ~ sum_{k=1}^{n-1} 2(1-k/n) c_k - sum_{k=g}^{n+g-1} c_k     (test gap g)
"""
import argparse, json
import numpy as np
from scipy.special import ndtr
from scipy.optimize import brentq
from scipy.stats import norm

GX, GW = np.polynomial.legendre.leggauss(64)


def Phi2(a, b, r):
    """P(Z1<=a, Z2<=b), standard bivariate normal corr r; vectorised in a, b (same shape)."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    lo = -12.0
    hi = np.maximum(a, lo)
    z = 0.5 * (hi - lo)[..., None] * GX + 0.5 * (hi + lo)[..., None]
    f = norm.pdf(z) * ndtr((b[..., None] - r * z) / np.sqrt(1 - r * r))
    return (0.5 * (hi - lo)[..., None] * GW * f).sum(-1)


ap = argparse.ArgumentParser()
ap.add_argument("--phi", type=float, default=0.99)
ap.add_argument("--r", type=float, default=0.5)
ap.add_argument("--alphas", default="0.05,0.01,0.005")
ap.add_argument("--kmax", type=int, default=6000)
ap.add_argument("--ns", default="2000,10000")
ap.add_argument("--gaps", default="1,20,100,500,3000")
a = ap.parse_args()
r = a.r
x, w = np.polynomial.legendre.leggauss(80)
res = []
for alpha in [float(t) for t in a.alphas.split(",")]:
    q = brentq(lambda v: 1 - Phi2(np.array(v), np.array(v), r) - alpha, -5, 10, xtol=1e-14)
    lo = r * q - 9 * np.sqrt(1 - r * r)
    y2 = 0.5 * (q - lo) * x + 0.5 * (q + lo)
    dn = norm.pdf(y2, r * q, np.sqrt(1 - r * r)) * 0.5 * (q - lo) * w
    dn /= dn.sum()
    k = np.arange(1, a.kmax + 1)
    c = (a.phi ** k)[:, None]
    s = np.sqrt(1 - c * c)
    # P(max(X1_k, X2_k) > q | X_0 = (q, y2)): conditional mean c*(q, y2), cov (1-c^2) R
    m1 = c * q; m2 = c * y2[None, :]
    pk = 1 - Phi2((q - m1) / s * np.ones_like(m2), (q - m2) / s, r)
    ck = (pk * dn[None, :]).sum(1) - alpha
    row = {"phi": a.phi, "r": r, "alpha": alpha, "q": q, "Sigma": float(ck.sum()), "c_tail": float(ck[-1])}
    for n in [int(t) for t in a.ns.split(",")]:
        l = int(np.floor(alpha * (n + 1)))
        kk = np.arange(1, n)
        nA = float((2 * (1 - kk / n) * ck[:n - 1]).sum())
        for g in [int(t) for t in a.gaps.split(",")]:
            idx = np.arange(g, n + g)
            idx = idx[idx <= a.kmax]
            nB = -float(ck[idx - 1].sum())
            row[f"n{n}_g{g}"] = {"nA": nA, "nB": nB, "pred_excess": nA + nB, "pred_fail": l / (n + 1) + (nA + nB) / n}
    res.append(row)
    print(json.dumps(row), flush=True)
np.save
