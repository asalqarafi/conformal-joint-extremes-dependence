"""Figure 5: relative size of the boundary sum, Sigma_f(alpha)/alpha, as the level decreases.
Regime switching (hidden-state tail dominance): converges to (Z-I)_aa / pi_a = 4 and 49 (Proposition).
Gaussian AR(1) and the bivariate Gaussian VAR(1) max-score: diverges."""
import numpy as np
from scipy.stats import norm
from figstyle import plt, save, load, grid, panel, TEXTWIDTH, BLUE, ORANGE, AQUA, INK, GRAY
from hmm_exact2 import build

al = np.logspace(-4, -1, 37)
fig, axs = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.4))
ax = axs[0]
for p, c, mk, lim in [(0.9, BLUE, "o", 4.0), (0.99, ORANGE, "s", 49.0)]:
    M = build("msw", {"p": p})
    y = [M.sigmas(a)[1] / a for a in al]
    ax.plot(al, y, color=c, marker=mk, markevery=6, label=rf"switching, stay ${p}$")
    ax.axhline(lim, color=c, ls="--", lw=0.8)
ax.text(1.2e-4, 4.4, "limit 4", fontsize=8, va="bottom"); ax.text(1.2e-4, 44, "limit 49", fontsize=8, va="top")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel(r"level $\alpha$"); ax.set_ylabel(r"$\Sigma_f(\alpha)/\alpha$")
ax.set_ylim(1, 100); ax.legend(loc="center right", fontsize=7.5); grid(ax); panel(ax, "a")
ax = axs[1]
for phi, c, mk in [(0.5, BLUE, "o"), (0.9, ORANGE, "s")]:
    k = np.arange(1, 2000)[:, None]; pk = phi ** k
    q = norm.isf(al)[None, :]
    S = (norm.sf(q * np.sqrt((1 - pk) / (1 + pk))) - al[None, :]).sum(0)
    ax.plot(al, S / al, color=c, marker=mk, markevery=6, label=rf"AR(1), $\phi={phi}$")
V = {phi: load(f"var_boundary_phi{phi}.jsonl") for phi in ("0.5", "0.9")}
for phi, c in [("0.5", BLUE), ("0.9", ORANGE)]:
    ax.plot([r["alpha"] for r in V[phi]], [r["Sigma"] / r["alpha"] for r in V[phi]], marker="D", ls=":", color=c, mfc="white",
            label=rf"VAR(1) max, $\phi={phi}$")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel(r"level $\alpha$"); ax.set_ylabel(r"$\Sigma_f(\alpha)/\alpha$")
ax.set_ylim(1, 3e5); ax.legend(loc="upper right", fontsize=7); grid(ax); panel(ax, "b")
fig.tight_layout()
save(fig, "fig05_extremes")
