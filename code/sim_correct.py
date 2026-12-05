"""Monte Carlo check of the boundary-corrected randomised rank (Algorithm 1) with an independent pilot sample.
For each batch: simulate one independent pilot series of length n_pilot, estimate Sigma_f_hat by the local
estimator of boundary_estimate.py (window h = alpha/2, L lags); then simulate `batch` calibration+test series
(consecutive calibration of length n, test at n+1) and record
  plain split conformal (rank l = floor(alpha(n+1))) and the corrected rank with mean alpha(n+1) - Sigma_f_hat
  (randomisation between the two adjacent integer ranks, its expected miss is recorded exactly).
"""
import argparse, json
import numpy as np
from sim_cov import simulate
from boundary_estimate import sigma_hat

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="var1")
ap.add_argument("--prm", default='{"phi":0.9,"r":0.5}')
ap.add_argument("--n", type=int, default=1000)
ap.add_argument("--alpha", type=float, default=0.05)
ap.add_argument("--reps", type=int, default=100000)
ap.add_argument("--batch", type=int, default=1000)
ap.add_argument("--npilot", type=int, default=50000)
ap.add_argument("--L", type=int, default=200)
ap.add_argument("--seed", type=int, default=1)
a = ap.parse_args()
prm = json.loads(a.prm)
rng = np.random.default_rng(a.seed)
n, al = a.n, a.alpha
l = int(np.floor(al * (n + 1)))
mp = 0; mc = 0.0; done = 0; sh = []
while done < a.reps:
    b = min(a.batch, a.reps - done)
    pilot = simulate(a.model, prm, a.npilot, 1, rng)[0].max(axis=1)
    sf, _ = sigma_hat(pilot, al, a.L)
    sh.append(sf)
    x = al * (n + 1) - sf
    lo = int(np.floor(x)); w = x - lo
    Y = simulate(a.model, prm, n + 1, b, rng).max(axis=2)
    cal = -np.sort(-Y[:, :n], axis=1); test = Y[:, n]
    mp += int((test > cal[:, l - 1]).sum())
    m_lo = (test > cal[:, lo - 1]) if lo >= 1 else np.zeros(b, bool)
    m_hi = test > cal[:, lo]
    mc += float(((1 - w) * m_lo + w * m_hi).sum())
    done += b
P, C = mp / a.reps, mc / a.reps
print(json.dumps({"model": a.model, "prm": prm, "n": n, "alpha": al, "l": l, "reps": a.reps, "npilot": a.npilot, "L": a.L,
                  "miss_plain": P, "se_plain": float(np.sqrt(P * (1 - P) / a.reps)),
                  "miss_corr": C, "se_corr": float(np.sqrt(C * (1 - C) / a.reps)),
                  "sigma_hat_mean": float(np.mean(sh)), "sigma_hat_sd": float(np.std(sh)), "batches": len(sh)}))
