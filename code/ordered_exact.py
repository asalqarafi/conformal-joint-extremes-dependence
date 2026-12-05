"""Exact miscoverage for a finite-state hidden Markov model whose emission laws have strictly ordered,
disjoint supports (state 0 lowest, state M-1 highest). Within a state the scores are i.i.d. continuous,
so, given the occupation vector N over the m = n+1 compared positions (calibration 1..n, test n+g), a test
point in state s is among the l largest with probability
    Psi_s(N) = clip((l - sum_{r>s} N_r) / N_s, 0, 1).
R = sum_{N,s} P(N, H_test = s) Psi_s(N), computed by a forward dynamic programme over (N, state).
Exact rational arithmetic (fractions) for small m; float64 for larger m (3 states).
Also: second-order prediction p_m + (kappa_f + sum_{k<g} b_k)/m with kappa from the fundamental matrix,
and the decomposition into A_n (independent test) and B_n.
"""
import argparse, json
from fractions import Fraction as Fr
import numpy as np


def stationary(T):
    w, V = np.linalg.eig(np.asarray(T, float).T)
    p = np.real(V[:, np.argmin(abs(w - 1))]); return p / p.sum()


def coefficients(T, a, p, g):
    """kappa_f(p), sum_{k<g} b_k(p), kappa_b(p) for the ordered-support model (active state a, level p)."""
    T = np.asarray(T, float); M = len(T); pi = stationary(T)
    pg = pi[a + 1:].sum()
    w = np.array([0.0] * a + [(p - pg) / pi[a]] + [1.0] * (M - a - 1))
    Pi = np.outer(np.ones(M), pi)
    Z = np.linalg.inv(np.eye(M) - T + Pi)
    Tr = (T.T * pi[None, :]) / pi[:, None]
    Zr = np.linalg.inv(np.eye(M) - Tr + Pi)
    kf = float((Z - np.eye(M))[a] @ w); kb = float((Zr - np.eye(M))[a] @ w)
    bsum = 0.0; Tk = np.eye(M)
    for k in range(1, g):
        Tk = Tk @ Tr; bsum += float((Tk - Pi)[a] @ w)
    return kf, bsum, kb


def exact_fraction(T, n, l, g, indep=False):
    """T: list of lists of Fractions. Returns P(fail) as a Fraction. 3 states only for brevity of the state."""
    M = len(T)
    # stationary distribution exactly: solve pi T = pi with fractions (Gaussian elimination)
    A = [[T[j][i] - (1 if i == j else 0) for j in range(M)] for i in range(M)]
    A[-1] = [Fr(1)] * M; bvec = [Fr(0)] * (M - 1) + [Fr(1)]
    for c in range(M):
        piv = next(r for r in range(c, M) if A[r][c] != 0); A[c], A[piv] = A[piv], A[c]; bvec[c], bvec[piv] = bvec[piv], bvec[c]
        for r in range(M):
            if r != c and A[r][c] != 0:
                f = A[r][c] / A[c][c]; A[r] = [x - f * y for x, y in zip(A[r], A[c])]; bvec[r] -= f * bvec[c]
    pi = [bvec[i] / A[i][i] for i in range(M)]
    dist = {}
    for s in range(M):
        N = [0] * M; N[s] = 1; dist[(tuple(N), s)] = pi[s]
    for _ in range(n - 1):
        nd = {}
        for (N, s), pr in dist.items():
            for r in range(M):
                if T[s][r] == 0: continue
                N2 = list(N); N2[r] += 1; key = (tuple(N2), r)
                nd[key] = nd.get(key, 0) + pr * T[s][r]
        dist = nd
    # test state law given the last calibration state (gap g) or independent
    Tg = [[Fr(int(i == j)) for j in range(M)] for i in range(M)]
    for _ in range(g):
        Tg = [[sum(Tg[i][k] * T[k][j] for k in range(M)) for j in range(M)] for i in range(M)]
    R = Fr(0)
    for (N, s), pr in dist.items():
        for r in range(M):
            q = pi[r] if indep else Tg[s][r]
            if q == 0: continue
            N2 = list(N); N2[r] += 1
            above = sum(N2[x] for x in range(r + 1, M))
            psi = min(max(Fr(l - above, N2[r]), Fr(0)), Fr(1))
            R += pr * q * psi
    return R


def exact_float(T, n, l, g, indep=False):
    """3-state float DP over (N1, N2, state); N0 = t - N1 - N2."""
    T = np.asarray(T, float); M = len(T); assert M == 3
    pi = stationary(T)
    D = np.zeros((n + 2, n + 2, M))
    D[0, 0, 0] = pi[0]; D[1, 0, 1] = pi[1]; D[0, 1, 2] = pi[2]
    for t in range(1, n):
        E = D @ T                                   # E[N1, N2, r] = sum_s D[N1,N2,s] T[s,r]
        D2 = np.zeros_like(D)
        D2[:, :, 0] = E[:, :, 0]
        D2[1:, :, 1] = E[:-1, :, 1]
        D2[:, 1:, 2] = E[:, :-1, 2]
        D = D2
    Tg = np.linalg.matrix_power(T, g)
    Q = np.tile(pi, (M, 1)) if indep else Tg
    W = D @ Q                                       # W[N1, N2, r] = P(N_cal = (.,N1,N2), H_test = r)
    t = n + 1
    N1 = np.arange(n + 2)[:, None]; N2 = np.arange(n + 2)[None, :]
    R = 0.0
    for r in range(M):
        n1 = N1 + (r == 1); n2 = N2 + (r == 2); n0 = t - n1 - n2
        Nr = [n0, n1, n2][r]
        above = sum([n0, n1, n2][x] for x in range(r + 1, M))
        with np.errstate(divide="ignore", invalid="ignore"):
            psi = np.clip((l - above) / np.maximum(Nr, 1), 0, 1)
        valid = (n0 >= 0) & (Nr >= 1)
        R += float((W[:, :, r] * np.where(valid, psi, 0.0)).sum())
    return R


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", default="[[0.95,0.04,0.01],[0.10,0.80,0.10],[0.05,0.25,0.70]]")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--ns", default="10,20,40")
    ap.add_argument("--gaps", default="1,2,5,20")
    ap.add_argument("--mode", default="fraction")
    ap.add_argument("--corrected", type=int, default=0)
    a = ap.parse_args()
    Tl = json.loads(a.T)
    T = np.array(Tl, float); pi = stationary(T)
    for n in [int(x) for x in a.ns.split(",")]:
        m = n + 1; l = int(np.floor(a.alpha * m))
        for g in [int(x) for x in a.gaps.split(",")] + [0]:
            indep = g == 0
            if a.mode == "fraction":
                Tf = [[Fr(str(x)) for x in row] for row in Tl]
                R = float(exact_fraction(Tf, n, l, max(g, 1), indep))
            else:
                R = exact_float(T, n, l, max(g, 1), indep)
            kf, bsum, kb = coefficients(T, 1, a.alpha, max(g, 1))
            coef = kf + kb if indep else kf + bsum
            pred = l / m + coef / m
            extra = {}
            if a.corrected:
                # randomised rank with mean alpha*m - coef (exact coefficient of the gap), exact DP for both ranks
                x = a.alpha * m - coef; j = int(np.floor(x)); om = x - j
                Rj = exact_float(T, n, j, max(g, 1), indep) if j >= 1 else 0.0
                Rj1 = exact_float(T, n, j + 1, max(g, 1), indep)
                Radj = (1 - om) * Rj + om * Rj1
                extra = {"R_adj": Radj, "m_adj_err": m * (Radj - a.alpha), "m32_adj_err": m ** 1.5 * abs(Radj - a.alpha),
                         "m_plain_err": m * (R - a.alpha), "ranks": [j, j + 1], "omega": om}
            print(json.dumps({"n": n, "m": m, "l": l, "alpha": a.alpha, "gap": "indep" if indep else g, "pi": pi.tolist(),
                              "R": R, "p_m": l / m, "kappa_f": kf, "kappa_b": kb, "coef": coef, "pred": pred,
                              "m_excess": m * (R - l / m), "m32_resid": m ** 1.5 * abs(R - pred), "mode": a.mode, **extra}), flush=True)
