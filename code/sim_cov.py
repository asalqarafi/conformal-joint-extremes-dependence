"""Monte Carlo miscoverage of split conformal for a joint-extreme score under temporal dependence.

Models (stationary start, d = 2):
  var1     : X_t = phi * X_{t-1} + e_t, e_t ~ N(0, [[1,r],[r,1]]) * sqrt(1-phi^2)  (unit stationary variance)
  msw      : 2-state Markov-switching, stay prob p; Y_t | R_t ~ N(0, sig_R^2 [[1,r],[r,1]])
Score: s = max(Y1, Y2) / scale (fixed function of the state; scale irrelevant for coverage).
Schemes:
  A : consecutive calibration S_1..S_n, test at n + gap
  B : randomized block calibration: block length b, common random offset U, one point per block,
      K = n // b points, test at n + gap
Output: miscoverage estimate with binomial standard error, per (alpha).
"""
import argparse, json, sys
import numpy as np


def simulate(model, prm, T, batch, rng):
    if model == "var1":
        phi, r = prm["phi"], prm["r"]
        L = np.linalg.cholesky(np.array([[1, r], [r, 1]]))
        x = rng.standard_normal((batch, 2)) @ L.T
        out = np.empty((batch, T, 2))
        c = np.sqrt(1 - phi ** 2)
        for t in range(T):
            out[:, t] = x
            x = phi * x + c * (rng.standard_normal((batch, 2)) @ L.T)
        return out
    if model == "msw":
        p, r, s0, s1 = prm["p"], prm["r"], prm["sig0"], prm["sig1"]
        L = np.linalg.cholesky(np.array([[1, r], [r, 1]]))
        R = (rng.random(batch) < 0.5).astype(np.int8)  # symmetric chain: stationary (1/2,1/2)
        sig = np.array([s0, s1])
        out = np.empty((batch, T, 2))
        for t in range(T):
            out[:, t] = (rng.standard_normal((batch, 2)) @ L.T) * sig[R][:, None]
            flip = rng.random(batch) >= p
            R = np.where(flip, 1 - R, R)
        return out
    raise ValueError(model)


def run(model, prm, n, gap, alphas, reps, batch, seed, scheme, b):
    rng = np.random.default_rng(seed)
    T = n + gap
    miss = {a: 0 for a in alphas}
    done = 0
    while done < reps:
        m = min(batch, reps - done)
        Y = simulate(model, prm, T, m, rng)
        S = Y.max(axis=2)
        test = S[:, n + gap - 1]
        if scheme == "A":
            cal = S[:, :n]
        else:
            K = n // b
            U = rng.integers(0, b, size=m)
            idx = U[:, None] + b * np.arange(K)[None, :]
            cal = np.take_along_axis(S[:, :n], idx, axis=1)
        cal = np.sort(cal, axis=1)
        N = cal.shape[1]
        for a in alphas:
            k = int(np.ceil((1 - a) * (N + 1)))
            q = cal[:, k - 1] if k <= N else np.full(m, np.inf)
            miss[a] += int((test > q).sum())
        done += m
    res = {}
    for a in alphas:
        p = miss[a] / reps
        res[str(a)] = {"miscov": p, "se": float(np.sqrt(p * (1 - p) / reps)), "N_cal": N}
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="var1")
    ap.add_argument("--prm", default='{"phi":0.9,"r":0.5}')
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--gap", type=int, default=1)
    ap.add_argument("--alphas", default="0.05,0.01,0.005")
    ap.add_argument("--reps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--scheme", default="A")
    ap.add_argument("--b", type=int, default=1)
    a = ap.parse_args()
    alphas = [float(x) for x in a.alphas.split(",")]
    res = run(a.model, json.loads(a.prm), a.n, a.gap, alphas, a.reps, a.batch, a.seed, a.scheme, a.b)
    print(json.dumps({"args": vars(a), "res": res}))
