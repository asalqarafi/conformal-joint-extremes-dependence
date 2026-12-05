"""Figure 6: Monte Carlo miss probability of split conformal prediction for the max-score of a persistent
bivariate Gaussian VAR(1) (phi = 0.99, n = 2000, 2*10^5 replications) against the gap, with the finite-n
second-order prediction built from the boundary terms c_k."""
import numpy as np
from figstyle import plt, save, load, grid, panel, TEXTWIDTH, BLUE, ORANGE, AQUA, INK, GRAY

MC = [r for r in load("var_gap_mc.jsonl") if r["prm"].get("phi") == 0.99]; PR = {r["alpha"]: r for r in load("var_gap_prediction.jsonl")}
fig, axs = plt.subplots(1, 3, figsize=(TEXTWIDTH, 2.1))
for ax, a, c, mk, lt in zip(axs, ["0.05", "0.01", "0.005"], [BLUE, ORANGE, AQUA], ["o", "s", "D"], "abc"):
    n = MC[0]["n"]; pm = np.floor(float(a) * (n + 1)) / (n + 1)
    g = [r["gap"] for r in MC]; y = [r["res"][a]["miscov"] for r in MC]; e = [2 * r["res"][a]["se"] for r in MC]
    ax.errorbar(g, y, yerr=e, marker=mk, color=c, ls="none", capsize=2, label="simulation")
    pg = sorted(int(k.split("_g")[1]) for k in PR[float(a)] if k.startswith(f"n{n}_g"))
    ax.plot(pg, [PR[float(a)][f"n{n}_g{x}"]["pred_fail"] for x in pg], color=INK, lw=0.9, ls="--", label="prediction")
    ax.axhline(pm, color=GRAY, lw=0.6, ls=":")
    ax.set_xscale("log"); ax.set_xlabel(r"gap $g$"); ax.set_title(rf"$\alpha={a}$")
    grid(ax); panel(ax, lt)
axs[0].set_ylabel("miss probability"); axs[0].legend(loc="lower right", fontsize=7, bbox_to_anchor=(1.0, 0.08))
axs[0].text(3000, 0.0505, r"$p_m$", fontsize=8, color=GRAY, va="bottom", ha="right")
fig.tight_layout()
save(fig, "fig06_var_gap")
