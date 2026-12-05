"""Figure 8: Monte Carlo miss probability minus alpha for ordinary split conformal prediction (rank
floor(alpha(n+1))) and for the boundary-corrected randomised rank with the coefficient estimated on an
independent pilot series (alpha = 0.05; error bars: two standard errors). Configurations in which the
mean corrected rank alpha(n+1) - kappa_hat is not at least one (VAR(1) with phi = 0.99 and n <= 500) are
outside the scope of Algorithm 1 and are not shown."""
from figstyle import plt, save, load, grid, panel, logx, TEXTWIDTH, BLUE, ORANGE, INK, GRAY

R = load("corrected_mc.jsonl")
cases = [("var1", {"phi": 0.0, "r": 0.5}, "independent"), ("var1", {"phi": 0.9, "r": 0.5}, r"VAR(1), $\phi=0.9$"),
         ("var1", {"phi": 0.99, "r": 0.5}, r"VAR(1), $\phi=0.99$"),
         ("msw", {"p": 0.99, "r": 0.5, "sig0": 1, "sig1": 3}, "switching")]
cases = [c for c in cases if any(r["model"] == c[0] and r["prm"] == c[1] for r in R)]
fig, axs = plt.subplots(1, len(cases), figsize=(TEXTWIDTH, 2.3), sharey=True, squeeze=False)
for ax, (mdl, prm, title), lt in zip(axs[0], cases, "abcd"):
    rs = sorted([r for r in R if r["model"] == mdl and r["prm"] == prm and r["alpha"] == 0.05
          and 0.05 * (r["n"] + 1) - r["sigma_hat_mean"] - 3 * r["sigma_hat_sd"] >= 1], key=lambda r: r["n"])
    n = [r["n"] for r in rs]
    ax.errorbar([x / 1.06 for x in n], [100 * (r["miss_plain"] - 0.05) for r in rs], yerr=[200 * r["se_plain"] for r in rs],
                marker="o", color=BLUE, capsize=2, label="split conformal")
    ax.errorbar([x * 1.06 for x in n], [100 * (r["miss_corr"] - 0.05) for r in rs], yerr=[200 * r["se_corr"] for r in rs],
                marker="s", color=ORANGE, capsize=2, label="corrected")
    ax.axhline(0, color=INK, lw=0.7)
    logx(ax, n); ax.set_xlabel(r"$n$"); ax.set_title(title, fontsize=7.5, loc="right"); grid(ax); panel(ax, lt)
axs[0][0].set_ylabel(r"miss $-\ \alpha$ (percentage points)")
h, l = axs[0][0].get_legend_handles_labels()
fig.tight_layout(rect=(0, 0, 1, 0.86))
fig.legend(h, l, loc="upper center", ncol=2, fontsize=7.5, bbox_to_anchor=(0.5, 1.0))
save(fig, "fig08_corrected_mc")
