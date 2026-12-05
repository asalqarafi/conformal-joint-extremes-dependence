"""Tail-dominant hidden state (Proposition 3): Sigma_f(alpha)/alpha and Sigma_b(alpha)/alpha for the two-state
switching model (stay probability p, scales 1 and 3, score sigma_s * max(Z1, Z2) with correlation 0.5) as
alpha decreases, against the limit (Z_T - I)_aa / pi_a. Usage: python code/tail_limits.py > results/tail_limits.jsonl
"""
import json
import numpy as np
from hmm_exact2 import build

for p in (0.9, 0.99):
    M = build("msw", {"p": p})
    Pi = np.outer(np.ones(2), M.pi)
    Z = np.linalg.inv(np.eye(2) - M.T + Pi) - np.eye(2)
    a = int(np.argmax([s for s in M.sig]))                      # the high-volatility state dominates the tail
    lim = Z[a, a] / M.pi[a]
    for al in (0.1, 0.05, 0.01, 1e-3, 1e-4, 1e-6, 1e-8):
        q, sf, sb = M.sigmas(al)
        print(json.dumps({"p": p, "alpha": al, "Sf/a": sf / al, "Sb/a": sb / al, "limit": lim}), flush=True)
