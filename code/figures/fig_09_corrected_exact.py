"""Figure 9: exact miss probability of the corrected randomised rank with the exact coefficient, compared with
split conformal prediction (ordered-support cycle and its reversal, alpha = 0.45, gaps 1, 2, 5 and an
independent test point): absolute error |R - alpha| against m on logarithmic axes."""
import numpy as np
from figstyle import plt, save, load, grid, panel, logx, TEXTWIDTH, BLUE, ORANGE, AQUA, INK, GRAY

fig, axs = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.4), sharey=True)
st = {"1": (BLUE, "o"), "2": (ORANGE, "s"), "5": (AQUA, "D"), "indep": (INK, "^")}
for ax, nm, title, lt in zip(axs, ["corrected_exact_cycle.jsonl", "corrected_exact_cycle_rev.jsonl"], ["cycle", "reversed cycle"], "ab"):
    try:
        R = load(nm)
    except FileNotFoundError:
        continue
    ms = sorted({r["m"] for r in R})
    for g, (c, mk) in st.items():
        rs = sorted([r for r in R if str(r["gap"]) == g], key=lambda r: r["m"])
        lab = "independent" if g == "indep" else rf"$g={g}$"
        ax.plot([r["m"] for r in rs], [abs(r["m_plain_err"]) / r["m"] for r in rs], marker=mk, color=c, ls="--", mfc="white")
        ax.plot([r["m"] for r in rs], [abs(r["m_adj_err"]) / r["m"] for r in rs], marker=mk, color=c, label=lab)
    m0 = np.array([ms[0], ms[-1]], float)
    ax.plot(m0, 0.5 / m0, color=GRAY, lw=0.7, ls=":"); ax.plot(m0, 0.3 / m0 ** 1.5, color=GRAY, lw=0.7, ls=":")
    ax.set_yscale("log"); logx(ax, ms); ax.set_xlabel(r"$m=n+1$"); ax.set_title(title, fontsize=8); grid(ax); panel(ax, lt)
axs[0].set_ylabel(r"$|R-\alpha|$")
h, l = axs[0].get_legend_handles_labels()
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.legend(h, l, loc="upper center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, 1.0))
save(fig, "fig09_corrected_exact")
