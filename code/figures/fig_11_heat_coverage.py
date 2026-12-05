"""Figure 11: rolling evaluation 1980-2025 of the joint heat score: miss rate of split conformal prediction
and of the corrected randomised rank against the gap, alpha = 0.05 (error bars: two moving-block bootstrap
standard errors)."""
import json, os
from figstyle import plt, save, grid, panel, logx, TEXTWIDTH, BLUE, ORANGE, INK, GRAY, RES

D = json.load(open(os.path.join(RES, "app_heat.json")))
ns = sorted({r["n"] for r in D["rows"]})
fig, axs = plt.subplots(1, len(ns), figsize=(TEXTWIDTH, 2.2), sharey=True)
for ax, n, lt in zip(axs, ns, "abc"):
    rs = sorted([r for r in D["rows"] if r["n"] == n and r["alpha"] == 0.05], key=lambda r: r["gap"])
    g = [r["gap"] for r in rs]
    ax.errorbar([x / 1.06 for x in g], [100 * r["miss"] for r in rs], yerr=[200 * r["se"] for r in rs], marker="o", color=BLUE,
                capsize=2, label="split conformal")
    ax.errorbar([x * 1.06 for x in g], [100 * r["miss_adj"] for r in rs], yerr=[200 * r["se_adj"] for r in rs], marker="s",
                color=ORANGE, capsize=2, label="corrected")
    ax.axhline(5, color=INK, lw=0.7); ax.axhline(100 * rs[0]["first_order"], color=GRAY, lw=0.6, ls=":")
    logx(ax, g); ax.set_xlabel(r"gap $g$ (days)"); ax.set_title(rf"$n={n}$ days", fontsize=8); grid(ax); panel(ax, lt)
axs[0].set_ylabel("miss rate (%)")
axs[0].legend(loc="upper left", fontsize=7)
fig.tight_layout()
save(fig, "fig11_heat_coverage")
