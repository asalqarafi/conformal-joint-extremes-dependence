"""Figure 3: the ordered-support theorem on the three-state chain of Section 6 (alpha = 0.2, exact dynamic
programme). (a) m(R - p_m) for the adjacent and the independent test point against the predicted
coefficients; (b) the scaled remainder m^{3/2}|R - p_m - coef/m|."""
from figstyle import plt, save, load, grid, panel, TEXTWIDTH, BLUE, ORANGE, INK

A = load("ordered_A.jsonl")
fl = {}
for r in A:                                  # float rows supersede fraction rows for the same (n, gap)
    k = (r["n"], str(r["gap"]))
    if k not in fl or r["mode"] == "float":
        fl[k] = r
fig, axs = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.3))
for gap, c, mk, lab in [("1", BLUE, "o", r"adjacent ($g=1$)"), ("indep", ORANGE, "s", "independent")]:
    rs = sorted([r for (n, g), r in fl.items() if g == gap], key=lambda r: r["m"])
    axs[0].plot([r["m"] for r in rs], [r["m_excess"] for r in rs], marker=mk, color=c, label=lab)
    axs[0].axhline(rs[0]["coef"], color=c, ls="--", lw=0.9)
    axs[1].plot([r["m"] for r in rs], [r["m32_resid"] for r in rs], marker=mk, color=c, label=lab)
r0 = fl[(1280, "1")]
axs[0].text(1300, r0["kappa_f"] - 0.12, ha="right", va="top", s=r"$\Sigma_f=%.3f$" % r0["kappa_f"], fontsize=8)
axs[0].text(12, r0["kappa_f"] + r0["kappa_b"] + 0.08, r"$\Sigma_f+\Sigma_b=%.3f$" % (r0["kappa_f"] + r0["kappa_b"]), fontsize=8, va="bottom")
for ax, yl in zip(axs, [r"$m\,(R-p_m)$", r"$m^{3/2}\,|R-p_m-\kappa/m|$"]):
    ax.set_xscale("log"); ax.set_xlabel(r"$m=n+1$"); ax.set_ylabel(yl); grid(ax)
axs[0].set_ylim(0, 4.6); axs[0].legend(loc="lower right")
axs[1].set_ylim(0, None)
panel(axs[0], "a"); panel(axs[1], "b")
fig.tight_layout()
save(fig, "fig03_ordered")
