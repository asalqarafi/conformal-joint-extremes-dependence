"""Case study: joint extreme heat at two stations (NOAA GHCN-Daily TMAX, New York Central Park and Boston Logan).

Score S_t = max(z_NY,t, z_BOS,t), z = standardised daily-maximum-temperature anomaly. The day-of-year mean and
standard deviation are three-harmonic regressions fitted on the training period 1940-1979; the boundary sums are
estimated on the same training period (boundary_estimate.py). Evaluation 1980-2025: for every origin t the
calibration window is S_{t-n+1..t} and the test point is S_{t+g}. A miss is S_{t+g} > the l-th largest
calibration score. Reported per (n, g, alpha): empirical miscoverage of split conformal (rank l) and of the
boundary-corrected randomised rank (Algorithm 1), the first-order value l/(n+1), the second-order prediction, and a moving-block
bootstrap standard error over years. Usage: python code/app_heat.py > results/app_heat.json
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from boundary_estimate import boundary_terms

ST = ["USW00094728", "USW00014739"]


def load():
    cols = []
    for st in ST:
        d = np.genfromtxt(os.path.join(ROOT, "data", f"tmax_{st}.csv"), delimiter=",", skip_header=1,
                          dtype=[("date", "U10"), ("t", float)])
        cols.append(d)
    dates = cols[0]["date"]
    assert all((c["date"] == dates).all() for c in cols)
    return dates, np.stack([c["t"] / 10.0 for c in cols], axis=1)


def harmonics(doy, K=3):
    w = 2 * np.pi * doy / 365.25
    X = [np.ones_like(w)]
    for k in range(1, K + 1):
        X += [np.cos(k * w), np.sin(k * w)]
    return np.stack(X, 1)


def anomalies(dates, T, train):
    doy = np.array([np.datetime64(d).astype("datetime64[D]").astype(int) for d in dates]) % 365.25
    X = harmonics(doy)
    Z = np.empty_like(T)
    for j in range(T.shape[1]):
        beta = np.linalg.lstsq(X[train], T[train, j], rcond=None)[0]
        r = T[:, j] - X @ beta
        gam = np.linalg.lstsq(X[train], np.log(r[train] ** 2 + 1e-6), rcond=None)[0]
        sd = np.exp(0.5 * X @ gam)
        z = r / sd
        Z[:, j] = (z - z[train].mean()) / z[train].std()
    return Z


def evaluate(S, start, n, g, alpha, sig_f, rng, B=500):
    T = len(S)
    origins = np.arange(max(start, n - 1), T - g)
    l = int(np.floor(alpha * (n + 1)))
    # sliding windows: the l-th largest of S_{t-n+1..t}
    from numpy.lib.stride_tricks import sliding_window_view
    W = sliding_window_view(S, n)[origins - n + 1]
    srt = -np.sort(-W, axis=1)
    test = S[origins + g]
    miss = test > srt[:, l - 1]
    # randomised corrected rank: l_lo = floor(x), l_lo + 1 with probability x - l_lo, x = alpha(n+1) - coef
    x = alpha * (n + 1) - sig_f
    lo = int(np.floor(x)); wgt = x - lo
    m_lo = test > srt[:, lo - 1] if lo >= 1 else np.zeros_like(miss)
    m_hi = test > srt[:, lo]
    miss_a = (1 - wgt) * m_lo + wgt * m_hi
    la = x
    # moving-block bootstrap over blocks of 365 origins
    blk = 365
    nb = len(origins) // blk
    mb = np.add.reduceat(miss[:nb * blk].astype(float), np.arange(0, nb * blk, blk)) / blk
    ma = np.add.reduceat(miss_a[:nb * blk].astype(float), np.arange(0, nb * blk, blk)) / blk
    idx = rng.integers(0, nb, size=(B, nb))
    return {"n": n, "gap": g, "alpha": alpha, "l": l, "l_adj": la, "origins": int(len(origins)),
            "miss": float(miss.mean()), "se": float(mb[idx].mean(1).std()),
            "miss_adj": float(miss_a.mean()), "se_adj": float(ma[idx].mean(1).std()),
            "first_order": l / (n + 1)}


def main():
    dates, T = load()
    train = np.array([d < "1980-01-01" for d in dates])
    Z = anomalies(dates, T, train)
    S = Z.max(1)
    start = int(np.argmax(~train))
    rng = np.random.default_rng(20261205)
    L = 120
    out = {"stations": ST, "days": int(len(S)), "train_days": int(train.sum()), "L": L,
           "lag1_corr": [float(np.corrcoef(Z[1:, j], Z[:-1, j])[0, 1]) for j in range(2)],
           "contemp_corr": float(np.corrcoef(Z[:, 0], Z[:, 1])[0, 1]), "levels": {}, "rows": []}
    for alpha in (0.1, 0.05, 0.02):
        c, b = boundary_terms(S[train], alpha, L)
        out["levels"][str(alpha)] = {"Sigma_f": float(c.sum()), "Sigma_b": float(b.sum()),
                                     "c": c[:30].tolist(), "b": b[:30].tolist()}
        for n in (90, 180, 365):
            for g in (1, 7, 30, 90):
                coef = c.sum() + b[:g - 1].sum()
                r = evaluate(S, start, n, g, alpha, float(c.sum() + b[:g - 1].sum()), rng)
                r["pred_second_order"] = r["first_order"] + coef / n
                r["coef"] = float(coef)
                out["rows"].append(r)
                print(json.dumps(r), file=sys.stderr, flush=True)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
