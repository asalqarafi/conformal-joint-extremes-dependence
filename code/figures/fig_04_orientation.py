"""Figure 4: time orientation. (a) Ordered-support three-state cycle (stay 1/2) and its reversal: m(R - p_m)
converges to +1/3 and -1/3 (exact dynamic programme, alpha = 0.45). (b) Overlapping emissions (cycle with
scales 1, 2, 4, stay 0.8, alpha = 0.05): the adjacent-test coefficient of a chain equals the backward
coefficient of its reversal, while the independent-test coefficient is the same for both."""
from figstyle import plt, save, load, grid, panel, TEXTWIDTH, BLUE, ORANGE, INK, GRAY

fig, axs = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.3))
ax = axs[0]
for nm, c, mk, lab in [("ordered_cycle.jsonl", BLUE, "o", "cycle"), ("ordered_cycle_rev.jsonl", ORANGE, "s", "reversed cycle")]:
    rs = sorted([r for r in load(nm) if r["gap"] == 1], key=lambda r: r["m"])
    ax.plot([r["m"] for r in rs], [r["m_excess"] for r in rs], marker=mk, color=c, label=lab)
for y in (1 / 3, -1 / 3):
    ax.axhline(y, color=INK, ls="--", lw=0.9)
ax.axhline(0, color=GRAY, lw=0.6, ls=":")
ax.text(300, 1 / 3 + 0.04, r"$+1/3$", fontsize=8, ha="center", va="bottom")
ax.text(300, -1 / 3 - 0.04, r"$-1/3$", fontsize=8, ha="center", va="top")
ax.set_xscale("log"); ax.set_xlabel(r"$m=n+1$"); ax.set_ylabel(r"$m\,(R_n^{(1)}-p_m)$"); ax.set_ylim(-0.6, 0.6)
ax.legend(loc="center right"); grid(ax); panel(ax, "a")
ax = axs[1]
G = load("hmm_exact_grid.jsonl")
gaps = [1, 2, 5, 10, 100]
for rev, c, mk, lab in [(0, BLUE, "o", "cycle"), (1, ORANGE, "s", "reversed cycle")]:
    r = max([r for r in G if r["model"] == "cyc" and r["prm"].get("reverse", 0) == rev and r["alpha"] == 0.05], key=lambda r: r["n"])
    ax.plot(gaps, [r[f"n_excess_g{g}"] for g in gaps], marker=mk, color=c, label=lab)
ax.axhline(r["Sigma_f"] + r["Sigma_b"], color=INK, ls="--", lw=0.9)
ax.text(100, r["Sigma_f"] + r["Sigma_b"] - 0.012, r"$\Sigma_f+\Sigma_b$ (both chains)", fontsize=8, ha="right", va="top")
ax.set_xscale("log"); ax.set_xlabel(r"gap $g$"); ax.set_ylabel(r"$n\,(R_n^{(g)}-p_m)$")
ax.set_ylim(0.08, 0.27); ax.legend(loc="lower right"); grid(ax); panel(ax, "b")
fig.tight_layout()
save(fig, "fig04_orientation")
