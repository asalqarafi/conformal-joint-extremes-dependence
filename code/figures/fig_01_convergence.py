"""Figure 1: exact first-order excess n(R - l/(n+1)) of the adjacent test point against n, compared with the
boundary sum Sigma_f. (a) two-state volatility switching (stay 0.9), excess divided by alpha for three levels;
(b) the non-reversible three-state cycle and its time reversal at alpha = 0.05."""
import json
from figstyle import plt, save, load, grid, panel, TEXTWIDTH, BLUE, ORANGE, AQUA, INK, GRAY

G = load("hmm_exact_grid.jsonl")
fig, axs = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.3))
ax = axs[0]
for a, c, mk in [(0.05, BLUE, "o"), (0.01, ORANGE, "s"), (0.005, AQUA, "D")]:
    rs = sorted([r for r in G if r["model"] == "msw" and r["prm"] == {"p": 0.9} and r["alpha"] == a], key=lambda r: r["n"])
    ax.plot([r["n"] for r in rs], [r["n_excess_g1"] / a for r in rs], marker=mk, color=c, label=rf"$\alpha={a}$")
ax.axhline(4.0, color=INK, ls="--", lw=0.9)
ax.text(7000, 4.1, r"$\Sigma_f/\alpha=4$", fontsize=8, ha="right", va="bottom")
ax.set_xscale("log"); ax.set_xlabel(r"calibration size $n$"); ax.set_ylabel(r"$n\,(R_n^{(1)}-p_m)/\alpha$")
ax.set_ylim(3.0, 4.4); ax.legend(loc="center right"); grid(ax); panel(ax, "a")
ax = axs[1]
for rev, c, mk, lab in [(0, BLUE, "o", "cycle"), (1, ORANGE, "s", "reversed cycle")]:
    rs = sorted([r for r in G if r["model"] == "cyc" and r["prm"].get("reverse", 0) == rev and r["alpha"] == 0.05], key=lambda r: r["n"])
    ax.plot([r["n"] for r in rs], [r["n_excess_g1"] for r in rs], marker=mk, color=c, label=lab)
    sf = rs[0]["Sigma_f"]
    ax.axhline(sf, color=c, ls="--", lw=0.9)
ax.text(260, 0.1262 + 0.001, r"$\Sigma_f=0.126$", fontsize=8, va="bottom")
ax.text(260, 0.1047 + 0.001, r"$\Sigma_f=0.105$", fontsize=8, va="bottom")
ax.set_xscale("log"); ax.set_xlabel(r"calibration size $n$"); ax.set_ylabel(r"$n\,(R_n^{(1)}-p_m)$")
ax.set_ylim(0.085, 0.135); ax.legend(loc="center right"); grid(ax); panel(ax, "b")
fig.tight_layout()
save(fig, "fig01_convergence")
