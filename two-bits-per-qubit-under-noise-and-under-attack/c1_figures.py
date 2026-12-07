"""Figures for Communication 1. Curves are closed forms; points come from data/c1_sdp.json
(semidefinite programs) and data/c1_runs.json (sampled runs), written by c1_sdp.py and
c1_runs.py. Intervals are 99.9% Wilson intervals.

Usage: python c1_figures.py      (writes ./figures/)
"""
import itertools
import json
from math import log2, sqrt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).resolve().parent
out = here / "figures"
out.mkdir(parents=True, exist_ok=True)
sdp = json.loads((here / "data" / "c1_sdp.json").read_text(encoding="utf-8"))
runs = json.loads((here / "data" / "c1_runs.json").read_text(encoding="utf-8"))


def wilson(k, n, z=3.2905267):
    ph = k / n
    den = 1 + z * z / n
    mid = (ph + z * z / (2 * n)) / den
    half = z * sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def points(counts):
    """Proportions and asymmetric 99.9% error bars from a list of (k, n)."""
    y = [k / n for k, n in counts]
    iv = [wilson(k, n) for k, n in counts]
    return y, [yy - lo for yy, (lo, hi) in zip(y, iv)], [hi - yy for yy, (lo, hi) in zip(y, iv)]

S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"          # categorical slots 1-3, fixed order
INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2,
    "ytick.labelcolor": INK2, "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "legend.frameon": False,
})


def style(ax):
    ax.grid(True, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def h2(x):
    x = np.clip(x, 1e-300, 1 - 1e-16)
    return -x * np.log2(x) - (1 - x) * np.log2(1 - x)


# ------------------------------------------------------------------ figure 1
fig, (a, b) = plt.subplots(1, 2, figsize=(11.2, 5.3), dpi=200)

p = np.linspace(1e-6, 0.75, 600)
sdc = 2 - h2(p) - p * log2(3)
one = 1 - h2(2 * p / 3)
pd = np.linspace(1e-6, 0.5, 400)
deph = 2 - h2(pd)
a.plot(100 * p, sdc, color=S1, lw=2, label="Superdense coding, depolarising noise")
a.plot(100 * p, one, color=S2, lw=2, label="One bit sent directly, same channel")
a.plot(100 * pd, deph, color=S3, lw=2, label="Superdense coding, dephasing noise")
rows = runs["superdense"]
a.plot([100 * r["p"] for r in rows], [r["mi_empirical"] for r in rows], "o", ms=5.5, mfc=SURF, mec=S1, mew=1.6,
       label="Sampled, 50,000 pairs per point")
a.axhline(1.0, color=AXIS, lw=0.9, ls=(0, (4, 3)))
lo_, hi_ = 0.0, 0.5
for _ in range(100):
    mid_ = (lo_ + hi_) / 2
    lo_, hi_ = (mid_, hi_) if 2 - h2(mid_) - mid_ * log2(3) > 1 else (lo_, mid_)
p_star = (lo_ + hi_) / 2
a.annotate(f"1 bit at p = {100 * p_star:.1f}%", xy=(100 * p_star, 1.0), xytext=(27, 1.42), color=INK, fontsize=10,
           arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
a.text(51, 1.05, "dephasing", color=INK2, fontsize=9.5, va="bottom")
a.text(42, 0.45, "superdense", color=INK2, fontsize=9.5)
a.text(6, 0.42, "direct", color=INK2, fontsize=9.5)
a.set_xlim(0, 76)
a.set_ylim(0, 2.05)
a.set_xlabel("Error probability p (%)")
a.set_ylabel("Mutual information (bits per qubit sent)")
a.set_title("(a) Information delivered against noise", loc="left")
a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=9.2, labelcolor=INK2, ncol=1)
style(a)

# exact frame survival: a codeword survives with at most three errors, so only the error
# patterns of weight <= 3 on its 24 positions are needed
masks, w3 = [], []
for w in range(4):
    for cols in itertools.combinations(range(24), w):
        masks.append(sum(1 << c for c in cols))
        w3.append(w)
masks, w3 = np.array(masks, dtype=np.int64), np.array(w3, dtype=np.int64)
pairs_nz = sum((((masks >> (2 * i)) & 3) != 0).astype(np.int64) for i in range(12))


def popcount(x):
    return sum(((x >> c) & 1) for c in range(24))


def same(pp):
    return float(((1 - pp) ** (12 - pairs_nz) * (pp / 3) ** pairs_nz).sum()) ** 56


split_counts = np.zeros(7, dtype=np.int64)
for s in range(0, len(masks), 256):
    e0, w0 = masks[s:s + 256, None], w3[s:s + 256, None]
    o = popcount(masks[None, :] & ~e0)
    split_counts += np.bincount((w0 + o).ravel(), minlength=7)
ks = np.arange(7)


def split(pp):
    return float((split_counts * (pp / 3) ** ks * (1 - pp) ** (24 - ks)).sum()) ** 28


pg = np.linspace(0, 0.085, 60)
b.plot(100 * pg, (1 - pg) ** 336, color=S1, lw=2, label="No code (336 pairs)")
b.plot(100 * pg, [same(x) if x > 0 else 1.0 for x in pg], color=S2, lw=2, label="Golay code, both bits of a pair in one codeword")
b.plot(100 * pg, [split(x) if x > 0 else 1.0 for x in pg], color=S3, lw=2, label="Golay code, the two bits in different codewords")
for cfg, col in (("no code", S1), ("same codeword", S2), ("split", S3)):
    rr = [r for r in runs["frames"] if r["layout"] == cfg]
    x = [100 * r["p"] for r in rr]
    y, lo, hi = points([(r["intact"], r["n"]) for r in rr])
    b.errorbar(x, y, yerr=[lo, hi], fmt="o", ms=5.5, mfc=SURF, mec=col, mew=1.6, ecolor=col, elinewidth=1.0, capsize=2.5)
b.text(5.25, 0.71, "split", color=INK2, fontsize=9.5)
b.text(1.25, 0.47, "same codeword", color=INK2, fontsize=9.5)
b.text(0.75, 0.10, "no code", color=INK2, fontsize=9.5)
b.set_xlim(-0.15, 8.6)
b.set_ylim(-0.03, 1.05)
b.set_xlabel("Error probability p (%)")
b.set_ylabel("Fraction of frames delivered")
b.set_title("(b) Frames of 672 bits delivered intact", loc="left")
b.plot([], [], "o", ms=5.5, mfc=SURF, mec=INK2, mew=1.6, label="Sampled, 400 frames per point, 99.9% intervals")
b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=9.2, labelcolor=INK2, ncol=1)
style(b)
fig.tight_layout(w_pad=2.5)
fig.savefig(out / "c1_fig1_noise_and_frames.png")
plt.close(fig)
print("saved c1_fig1_noise_and_frames.png")

# ------------------------------------------------------------------ figure 2
fig, (a, b) = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=200)
d = np.linspace(0, 0.5, 400)
a.plot(d, 0.5 + np.sqrt(d * (1 - d)), color=S1, lw=2, label="1/2 + √(d(1 − d))")
r1 = sdp["one_bit_z"]
a.plot([r["d"] for r in r1], [r["p_guess"] for r in r1], "s", ms=6.5, mfc=SURF, mec=INK2, mew=1.5,
       label="Semidefinite program")
s1 = runs["pingpong"]["one_bit_z"]
x = [r["d"] for r in s1]
y, lo, hi = points([r["eavesdropper_names"] for r in s1])
a.errorbar(x, y, yerr=[lo, hi], fmt="o", ms=4, color=INK2, elinewidth=1.0, capsize=2.5, label="Attack simulated, 2,000 runs, 99.9% intervals")
a.set_xlim(-0.01, 0.51)
a.set_ylim(0.2, 1.03)
a.set_xlabel("Probability of detection in a control run, d")
a.set_ylabel("Probability of a correct guess")
a.set_title("(a) One bit per qubit, control in Z", loc="left")
a.legend(loc="lower right", fontsize=9.2, labelcolor=INK2)
style(a)


def zxy(dd):
    return 0.25 * (np.sqrt(1 - 1.5 * dd) + 3 * np.sqrt(dd / 2)) ** 2


def zx(dd):
    aa = np.linspace(0, dd, 4001)
    return float(np.max(0.25 * (np.sqrt(np.clip(1 - 2 * aa - (dd - aa), 0, None)) + 2 * np.sqrt(aa) + np.sqrt(dd - aa)) ** 2))


b.plot(d, [zx(x) for x in d], color=S1, lw=2, label="Control in Z and X")
b.plot(d, zxy(d), color=S2, lw=2, label="Control in Z, X and Y")
r2 = [r for r in sdp["two_bits_zx"] if r["d"] != 0.375]
r3 = [r for r in sdp["two_bits_zxy"] if r["d"] != 0.375]
b.plot([r["d"] for r in r2], [r["p_guess"] for r in r2], "s", ms=6.5, mfc=SURF, mec=S1, mew=1.5)
b.plot([r["d"] for r in r3], [r["p_guess"] for r in r3], "s", ms=6.5, mfc=SURF, mec=S2, mew=1.5)
b.plot([], [], "s", ms=6.5, mfc=SURF, mec=INK2, mew=1.5, label="Semidefinite program")
b.annotate("Z and X", xy=(0.10, zx(0.10)), xytext=(0.03, 0.80), color=INK2, fontsize=9.5,
           arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
b.annotate("Z, X and Y", xy=(0.20, float(zxy(0.20))), xytext=(0.25, 0.66), color=INK2, fontsize=9.5,
           arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
b.set_xlim(-0.01, 0.51)
b.set_ylim(0.2, 1.03)
b.set_xlabel("Probability of detection in a control run, d")
b.set_ylabel("Probability of a correct guess")
b.set_title("(b) Two bits per qubit, two choices of control", loc="left")
b.legend(loc="lower right", fontsize=9.2, labelcolor=INK2)
style(b)
fig.tight_layout(w_pad=2.5)
fig.savefig(out / "c1_fig2_eavesdropping.png")
plt.close(fig)
print("saved c1_fig2_eavesdropping.png")
