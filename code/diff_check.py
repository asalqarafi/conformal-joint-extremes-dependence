"""Discrete differences of the conditional rank probability Psi_s(N) for a hidden Markov model with
overlapping emissions (two-state volatility switching, score = sigma_s * max(Z1, Z2)).
Given occupations N (test in state s excluded from the calibration counts N'), adding one calibration
point in state r changes Psi_s by
    Delta_r Psi_s(N) = - int P(Y(v) = l-1) w_r(v) g_s(v) dv,   Y(v) = sum_t Bin(N'_t, w_t(v)),
and the first-order prediction is  -(1/m) g_s(v*) w_r(v*) / fbar(v*),  sum_t N'_t w_t(v*) = l,
fbar = sum_t (N'_t / m) g_t. Reports m^2 * (difference - prediction) and m^2 * second differences.
"""
import argparse, json
import numpy as np
from scipy.stats import binom
from scipy.optimize import brentq
from hmm_exact2 import build


def py_eq(Np, w, j):
    """P(sum_t Bin(Np_t, w_t) = j) for two types, vectorised over rows of w (V, 2)."""
    k = np.arange(0, j + 1)
    out = np.zeros(len(w))
    for i, (w0, w1) in enumerate(w):
        out[i] = (binom.pmf(k, Np[0], w0) * binom.pmf(j - k, Np[1], w1)).sum()
    return out


ap = argparse.ArgumentParser()
ap.add_argument("--p", type=float, default=0.9)
ap.add_argument("--alpha", type=float, default=0.05)
ap.add_argument("--ms", default="100,200,400,800,1600,3200")
ap.add_argument("--shift", type=float, default=0.0, help="occupation perturbation in units of sqrt(m)")
a = ap.parse_args()
M = build("msw", {"p": a.p})
q = M.quantile(a.alpha)
xg, wg = np.polynomial.legendre.leggauss(16)
for m in [int(x) for x in a.ms.split(",")]:
    l = int(np.floor(a.alpha * m))
    N = np.round(m * M.pi + np.array([1, -1]) * a.shift * np.sqrt(m)).astype(int); N[-1] = m - N[:-1].sum()
    width = 14 * np.sqrt(a.alpha / m) / float(M.dens(np.array([q]))[0] @ M.pi)
    edges = np.linspace(q - width, q + width, 241)
    v = np.concatenate([0.5 * (b - c) * xg + 0.5 * (b + c) for c, b in zip(edges[:-1], edges[1:])])
    dv = np.concatenate([0.5 * (b - c) * wg for c, b in zip(edges[:-1], edges[1:])])
    w = M.surv(v); g = M.dens(v)
    row = {"p": a.p, "alpha": a.alpha, "m": m, "l": l, "shift": a.shift, "N": N.tolist()}
    for s in range(2):
        Np = N.copy(); Np[s] -= 1
        P1 = py_eq(Np, w, l - 1); P2 = py_eq(Np, w, l - 2)
        vs = brentq(lambda t: float(M.surv(np.array([t]))[0] @ Np) - l, q - 3, q + 3)
        ws = M.surv(np.array([vs]))[0]; gs = M.dens(np.array([vs]))[0]
        fb = float(gs @ Np) / m
        av = g @ Np                                  # a(v) = sum_t N'_t g_t(v)
        for k in range(3):                           # moments of the density a(v) P(Y(v) = l-1)
            Mk = float(((v - vs) ** k * av * P1 * dv).sum())
            row[f"m_M{k}_s{s}"] = m * (Mk - (1.0 if k == 0 else 0.0))
        for r in range(2):
            D = -float((P1 * w[:, r] * g[:, s] * dv).sum())
            pred = -gs[s] * ws[r] / (m * fb)
            row[f"m2_err_s{s}r{r}"] = m * m * (D - pred)
            row[f"mD_s{s}r{r}"] = m * D
            for t in range(2):
                D2 = float((w[:, r] * w[:, t] * g[:, s] * (P1 - P2) * dv).sum())
                row[f"m2_D2_s{s}r{r}t{t}"] = m * m * D2
    print(json.dumps(row), flush=True)
