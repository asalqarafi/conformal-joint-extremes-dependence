"""Figure 2: dependence of the excess miss probability on the gap g between the calibration block and the
test point (exact computation). The excess is divided by Sigma_f; the theory predicts 2 - lambda^(g-1) for
the symmetric two-state chain with lambda = 2p - 1, and 2 for an independent test point."""
import numpy as np
from figstyle import plt, save, load, grid, TEXTWIDTH, BLUE, ORANGE, INK, GRAY

G = load("hmm_exact_grid.jsonl")
gaps = [1, 2, 5, 10, 100, 1000]
fig, ax = plt.subplots(figsize=(TEXTWIDTH * 0.62, 2.4))
for p, a, c, mk in [(0.9, 0.05, BLUE, "o"), (0.99, 0.01, ORANGE, "s")]:
    rs = [r for r in G if r["model"] == "msw" and r["prm"] == {"p": p} and r["alpha"] == a]
    r = max(rs, key=lambda r: r["n"])
    lam = 2 * p - 1
    gg = np.logspace(0, 3.3, 200)
    ax.plot(gg, 2 - lam ** (gg - 1), color=c, lw=1.0)
    ax.plot(gaps, [r[f"n_excess_g{g}"] / r["Sigma_f"] for g in gaps], marker=mk, ls="none", color=c,
            label=rf"stay ${p}$, $\alpha={a}$, $n={r['n']}$")
    ax.plot([4000], [r["n_excess_ind"] / r["Sigma_f"]], marker=mk, ls="none", color=c, mfc="white")
ax.axhline(1, color=GRAY, lw=0.6, ls=":"); ax.axhline(2, color=GRAY, lw=0.6, ls=":")
ax.text(1.05, 0.97, "adjacent test point", fontsize=7.5, color=GRAY, va="top")
ax.text(1.05, 2.03, "independent test point", fontsize=7.5, color=GRAY, va="bottom")
ax.text(4000, 1.85, "indep.", fontsize=7.5, ha="center", va="top")
ax.set_xscale("log"); ax.set_xlabel(r"gap $g$"); ax.set_ylabel(r"$n\,(R_n^{(g)}-p_m)/\Sigma_f$")
ax.set_ylim(0.8, 2.25); ax.legend(loc="center right", fontsize=7.5); grid(ax)
fig.tight_layout()
save(fig, "fig02_gap_profile")
