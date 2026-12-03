"""Figure 2 of the overview article: the trade-off curve g(x) and the two benchmarks of teleportation.

Panel (a): g(x) = 1/2 + sqrt(x(1-x)) with the optima of two semidefinite programs of the series,
read from data/stored_optima.json. Panel (b): fidelity 1 - 2p/3 of a qubit teleported through a
pair with depolarising noise p, with the levels 2/3 and (1 + 1/sqrt(2))/2.

Usage: python overview_curve.py
"""
import json
from math import sqrt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).resolve().parent
stored = json.loads((here / "data" / "stored_optima.json").read_text(encoding="utf-8"))
BLUE, ORANGE, GREEN, INK, INK2, MUTED, AXIS, SURF = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e", "#898781", "#c3c2b7", "#fcfcfb"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.facecolor": SURF, "figure.facecolor": SURF,
                     "savefig.facecolor": SURF, "axes.spines.top": False, "axes.spines.right": False})


def g(x):
    return 0.5 + np.sqrt(x * (1 - x))


x_star = 0.5 - 1 / sqrt(8)
checks = []
fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.7), dpi=200)

xs = np.linspace(0, 0.5, 400)
a.plot(xs, g(xs), color=INK, lw=1.6, label="g(x) = 1/2 + √(x(1 − x))", zorder=2)
pp = stored["pingpong_one_bit"]
cd = stored["certified_deletion_one_qubit"]
a.plot([r["d_max"] for r in pp], [r["p_guess_sdp"] for r in pp], "s", ms=6.5, mfc="none", mec=BLUE, mew=1.5,
       label="eavesdropper, direct communication", zorder=3, clip_on=False)
a.plot([r["delta_x"] for r in cd], [r["sdp_z_guess"] for r in cd], "o", ms=3.8, color=ORANGE,
       label="holder, certified deletion", zorder=4, clip_on=False)
a.plot([x_star, x_star], [0.5, g(x_star)], color=MUTED, lw=0.9, ls=(0, (4, 3)))
a.plot([0, x_star], [g(x_star)] * 2, color=MUTED, lw=0.9, ls=(0, (4, 3)))
a.annotate("x = 14.6%\ng = 85.4%", (x_star, g(x_star)), xytext=(0.2, 0.69), color=INK2, fontsize=8.5,
           arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
a.set_xlim(0, 0.5), a.set_ylim(0.5, 1.005)
a.set_xlabel("disturbance allowed, x"), a.set_ylabel("best probability of guessing the bit")
a.set_title("(a) One curve, two problems", loc="left", fontsize=9.5, color=INK)
a.legend(frameon=False, fontsize=8, loc="lower right")
checks.append(max(abs(r["p_guess_sdp"] - g(r["d_max"])) for r in pp) < 1e-5)
checks.append(max(abs(r["sdp_z_guess"] - g(r["delta_x"])) for r in cd) < 1e-5)
checks.append(abs(1 - g(x_star) - x_star) < 1e-12)

ps = np.linspace(0, 0.75, 300)
f = 1 - 2 * ps / 3
bank = (1 + 1 / sqrt(2)) / 2
b.plot(ps, f, color=INK, lw=1.6)
b.axhline(bank, color=ORANGE, lw=1.1)
b.axhline(2 / 3, color=BLUE, lw=1.1)
b.text(0.745, bank + 0.012, "needed for a banknote: 85.4%", color=ORANGE, ha="right", fontsize=8.5)
b.text(0.02, 2 / 3 + 0.012, "best without entanglement: 2/3", color=BLUE, ha="left", fontsize=8.5)
p_bank, p_cl = 3 * x_star / 2, 0.5
b.plot([p_bank, p_cl], [bank, 2 / 3], "o", ms=4.5, color=INK, zorder=5)
b.text(p_bank - 0.012, bank - 0.045, f"p = {100 * p_bank:.1f}%", color=INK2, ha="right", fontsize=8.5)
b.text(p_cl - 0.012, 2 / 3 - 0.045, "p = 50%", color=INK2, ha="right", fontsize=8.5)
b.set_xlim(0, 0.75), b.set_ylim(0.5, 1.005)
b.set_xlabel("probability p of an error on the pair"), b.set_ylabel("fidelity of the teleported qubit")
b.set_title("(b) Two benchmarks for a link", loc="left", fontsize=9.5, color=INK)
checks.append(abs(1 - 2 * p_bank / 3 - bank) < 1e-12 and abs(1 - 2 * p_cl / 3 - 2 / 3) < 1e-12)

fig.tight_layout(w_pad=2.5)
(here / "figures").mkdir(exist_ok=True)
fig.savefig(here / "figures" / "ov_fig3_curve_and_benchmarks.png")
print("wrote figures/ov_fig3_curve_and_benchmarks.png")
print(f"{sum(checks)}/{len(checks)} checks passed")
raise SystemExit(0 if all(checks) else 1)
