"""Nonparametric estimate of the boundary terms of a stationary score sequence.

For a score series s_1..s_m and a level alpha, with empirical survival levels u_t = rank-based F_bar(s_t):
   c_k  = P(S_{t+k} > q_alpha | S_t = q_alpha) - alpha      (forward, k >= 1)
   b_k  = P(S_{t-k} > q_alpha | S_t = q_alpha) - alpha      (backward)
are estimated by local averaging over the times whose level u_t lies in the window |u_t - alpha| <= h:
   c_k_hat = mean{ 1[u_{t+k} <= alpha] : |u_t - alpha| <= h } - alpha.
Sigma_f_hat(alpha, L) = sum_{k=1}^L c_k_hat;  cost O(m log m + L * (number of window points)).
"""
import numpy as np


def levels(s):
    s = np.asarray(s, float)
    m = len(s)
    order = np.argsort(-s, kind="stable")
    u = np.empty(m)
    u[order] = (np.arange(1, m + 1)) / (m + 1)       # u small <=> score large
    return u


def boundary_terms(s, alpha, L, h=None):
    u = levels(s)
    m = len(u)
    h = alpha / 2 if h is None else h
    exc = (u <= alpha).astype(float)
    centre = np.flatnonzero(np.abs(u - alpha) <= h)
    c = np.empty(L); b = np.empty(L)
    for k in range(1, L + 1):
        f = centre[centre + k < m]
        bb = centre[centre - k >= 0]
        c[k - 1] = exc[f + k].mean() - alpha
        b[k - 1] = exc[bb - k].mean() - alpha
    return c, b


def sigma_hat(s, alpha, L, h=None):
    c, b = boundary_terms(s, alpha, L, h)
    return float(c.sum()), float(b.sum())


def corrected_rank(n, alpha, sigma_f):
    """Rank rule of Algorithm 1: l_adj = floor(alpha (n+1) - sigma_f), at least 1 (None if < 1)."""
    l = int(np.floor(alpha * (n + 1) - sigma_f))
    return l if l >= 1 else None
