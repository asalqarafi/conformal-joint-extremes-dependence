"""Figure 10: estimated boundary terms of the joint heat score (maximum of the standardised daily maximum
temperature anomalies at two stations), estimated on 1940-1979: forward c_k and backward b_k at alpha = 0.05."""
import json, os
import numpy as np
from figstyle import plt, save, grid, TEXTWIDTH, BLUE, ORANGE, INK, GRAY, RES

D = json.load(open(os.path.join(RES, "app_heat.json")))
lv = D["levels"]["0.05"]
k = np.arange(1, len(lv["c"]) + 1)
fig, ax = plt.subplots(figsize=(TEXTWIDTH * 0.62, 2.3))
ax.plot(k, lv["c"], marker="o", color=BLUE, label=r"forward $\hat c_k$")
ax.plot(k, lv["b"][:len(k)], marker="s", color=ORANGE, label=r"backward $\hat b_k$")
ax.axhline(0, color=INK, lw=0.7)
ax.set_xlabel(r"lag $k$ (days)"); ax.set_ylabel("excess exceedance probability")
ax.text(0.97, 0.55, r"$\hat\Sigma_f=%.2f$, $\hat\Sigma_b=%.2f$" % (lv["Sigma_f"], lv["Sigma_b"]), transform=ax.transAxes,
        ha="right", fontsize=8)
ax.legend(loc="upper right"); grid(ax)
fig.tight_layout()
save(fig, "fig10_heat_profile")
