"""Figure 7: the first-difference lemma for overlapping emissions. m^2 times the error of the first-order
formula for Delta_r Psi_s (s = r = high-volatility state, emission scales 1 and 3, stationary law (1/2, 1/2)),
at typical occupations N = round(m pi) and at occupations shifted by +-sqrt(m) and +2 sqrt(m) in the first
coordinate; exact Poisson-binomial computation with composite Gauss-Legendre quadrature. The quantity depends
on the chain only through pi, so the two stay probabilities give identical values and only p = 0.9 is shown."""
from figstyle import plt, save, load, grid, panel, logx, TEXTWIDTH, BLUE, ORANGE, AQUA, INK, GRAY

R = [r for r in load("first_differences.jsonl") if r["p"] == 0.9]
styles = [(0.0, BLUE, "o", r"$N=\mathrm{round}(m\pi)$"), (1.0, ORANGE, "s", r"$+\sqrt{m}$"), (-1.0, AQUA, "D", r"$-\sqrt{m}$"),
          (2.0, INK, "^", r"$+2\sqrt{m}$")]
alphas = sorted({r["alpha"] for r in R}, reverse=True)
fig, axs = plt.subplots(1, len(alphas), figsize=(TEXTWIDTH, 2.3))
for ax, a, lt in zip(axs, alphas, "abc"):
    ms = set()
    for sh, c, mk, lab in styles:
        rs = sorted([r for r in R if r["alpha"] == a and r.get("shift", 0.0) == sh], key=lambda r: r["m"])
        ms |= {r["m"] for r in rs}
        ax.plot([r["m"] for r in rs], [r["m2_err_s1r1"] for r in rs], marker=mk, color=c, label=lab)
    ms = sorted(ms); logx(ax, [ms[0], ms[len(ms) // 2], ms[-1]])
    ax.set_xlabel(r"$m$"); ax.set_title(rf"$\alpha={a}$", fontsize=8); ax.set_ylim(0, None); grid(ax); panel(ax, lt)
axs[0].set_ylabel(r"$m^2\,(\Delta_1\Psi_1-\mathrm{first\ order})$")
h, l = axs[0].get_legend_handles_labels()
fig.tight_layout(rect=(0, 0, 1, 0.88))
fig.legend(h, l, loc="upper center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, 1.0))
save(fig, "fig07_first_differences")
