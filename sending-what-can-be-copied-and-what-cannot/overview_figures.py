"""Circuit figure for the overview article, "Sending what can be copied, and what cannot", and a check that each circuit does what its caption says.

Every circuit is written once, as a list of operations. The same list is drawn (matplotlib only)
and executed (plain NumPy state vector, classical control written as quantum control, which gives
the same statistics). The checks are printed; the script fails if one does not pass.

Usage: python overview_figures.py [<out_dir>]
"""
import itertools
import sys
from math import sqrt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Circle, FancyBboxPatch

out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "figures"
out.mkdir(parents=True, exist_ok=True)

INK, INK2, MUTED, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#c3c2b7", "#fcfcfb"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10.5, "figure.facecolor": SURF, "axes.facecolor": SURF,
    "savefig.facecolor": SURF, "mathtext.fontset": "dejavusans",
})
TH = r"\theta"

# ----------------------------------------------------------------------------- the circuits
# An operation is (kind, column, wires, power). Kinds: H, X, Z on one wire; CX on (control, target);
# M measures a wire, which is classical from then on; CCX / CCZ apply X / Z to the target when the
# measured wire reads 1. `power` names a classical input (the gate is applied when it is 1).
# A stage is (column of the dashed line that ends it, lines of its label).

DENSE = dict(
    title="Superdense coding: two bits for one qubit sent",
    wires=["Alice", "Bob"],
    ops=[("H", 0, 0, None), ("CX", 1, (0, 1), None),
         ("X", 2.7, 0, "b_2"), ("Z", 3.7, 0, "b_1"),
         ("CX", 5.4, (0, 1), None), ("H", 6.4, 0, None), ("M", 7.4, 0, None), ("M", 7.4, 1, None)],
    stages=[(1.85, ["shared pair"]),
            (4.55, ["Alice: one of four", "operations, then she", "sends her qubit"]),
            (8.1, ["Bob measures the two", "qubits together:", "reads $b_1$, $b_2$"])],
)

TELEPORT = dict(
    title="Teleportation: one qubit for two bits sent",
    wires=["state", "Alice", "Bob"],
    ops=[("H", 0, 1, None), ("CX", 1, (1, 2), None),
         ("CX", 2.7, (0, 1), None), ("H", 3.7, 0, None), ("M", 4.7, 0, None), ("M", 4.7, 1, None),
         ("CCX", 6.4, (1, 2), None), ("CCZ", 7.4, (0, 2), None)],
    stages=[(1.85, ["shared pair"]),
            (5.55, ["Alice measures her two", "qubits together and", "sends the two bits"]),
            (8.1, ["Bob: one of four", "operations"])],
)

# ----------------------------------------------------------------------------- execution
I2 = np.eye(2, dtype=complex)
GATE = {"H": np.array([[1, 1], [1, -1]], dtype=complex) / sqrt(2),
        "X": np.array([[0, 1], [1, 0]], dtype=complex),
        "Z": np.array([[1, 0], [0, -1]], dtype=complex)}


def _kron(ms):
    r = np.eye(1, dtype=complex)
    for m in ms:
        r = np.kron(r, m)
    return r


def on(n, wire, u):
    return _kron([u if q == wire else I2 for q in range(n)])


def controlled(n, control, target, u):
    p0, p1 = np.diag([1, 0]).astype(complex), np.diag([0, 1]).astype(complex)
    return (_kron([p0 if q == control else I2 for q in range(n)])
            + _kron([p1 if q == control else (u if q == target else I2) for q in range(n)]))


def run(circuit, inputs=None, initial=None):
    """Final state vector. Wire 0 is the leftmost factor. `inputs` gives the classical values."""
    inputs = inputs or {}
    n = len(circuit["wires"])
    state = np.zeros(2**n, dtype=complex)
    state[0] = 1
    if initial is not None:  # an arbitrary state on wire 0, the rest in |0>
        state = np.kron(initial, np.eye(1, 2 ** (n - 1))[0])
    for kind, _col, wires, power in sorted(circuit["ops"], key=lambda o: o[1]):
        if kind in GATE:
            if power is None or inputs[power] == 1:
                state = on(n, wires, GATE[kind]) @ state
        elif kind == "CX":
            state = controlled(n, wires[0], wires[1], GATE["X"]) @ state
        elif kind in ("CCX", "CCZ"):
            state = controlled(n, wires[0], wires[1], GATE[kind[-1]]) @ state
    return state


def outcome_probabilities(state, wires):
    """Probabilities of the computational-basis outcomes on the listed wires."""
    n = int(np.log2(len(state)))
    probs = np.abs(state.reshape([2] * n)) ** 2
    return probs.sum(axis=tuple(q for q in range(n) if q not in wires))


def reduced(state, wire):
    n = int(np.log2(len(state)))
    t = np.moveaxis(state.reshape([2] * n), wire, 0).reshape(2, -1)
    return t @ t.conj().T


results = []


def check(name, value, expected, tol=1e-12):
    ok = abs(value - expected) <= tol
    results.append(ok)
    print(f"[{'ok' if ok else 'FAIL'}] {name}: {value:.12g} (expected {expected:.12g}, tol {tol:g})")


rng = np.random.default_rng(20261203)

print("1. Superdense coding")
worst = min(outcome_probabilities(run(DENSE, {"b_1": b1, "b_2": b2}), (0, 1))[b1, b2]
            for b1, b2 in itertools.product((0, 1), repeat=2))
check("Bob reads (b1, b2) on (Alice's wire, his wire), least probability over the four messages", worst, 1)

print("2. Teleportation")
worst_f, worst_p = 1.0, 0.0
for _ in range(50):
    psi = rng.normal(size=2) + 1j * rng.normal(size=2)
    psi /= np.linalg.norm(psi)
    final = run(TELEPORT, initial=psi)
    worst_f = min(worst_f, float(np.real(psi.conj() @ reduced(final, 2) @ psi)))
    worst_p = max(worst_p, float(np.max(np.abs(outcome_probabilities(final, (0, 1)) - 0.25))))
check("Bob's qubit is in the input state, least fidelity over 50 random states", worst_f, 1)
check("the two bits are uniform whatever the state (max deviation from 1/4)", worst_p, 0)

print(f"\n{sum(results)}/{len(results)} checks passed")

# ----------------------------------------------------------------------------- drawing
BOX = 0.62
X0, X1 = -0.9, 8.25                # ends of the wires, in columns
LEFT, RIGHT = 1.65, 0.1            # room for the wire names, and after the wires
LABELS, TOP = 1.75, 1.25           # room under the last wire for the stage labels, and above the first for the title
PANEL_IN = 5.8                     # width of a panel in inches; every panel has the same width in columns


def box(ax, col, y, text, face="white"):
    ax.add_patch(FancyBboxPatch((col - BOX / 2, y - BOX / 2), BOX, BOX, boxstyle="round,pad=0,rounding_size=0.06",
                                fc=face, ec=INK, lw=1.2, zorder=3))
    if text:
        ax.text(col, y, text, ha="center", va="center", fontsize=11, color=INK, zorder=4)


def draw(ax, circuit, rows_of_wires):
    wires, ops, stages = circuit["wires"], circuit["ops"], circuit["stages"]
    n = len(wires)
    measured = {w: col for kind, col, w, _ in ops if kind == "M"}
    for w in range(n):
        end = measured.get(w, X1)
        ax.plot([X0, end], [-w, -w], color=INK, lw=1.3, zorder=1, solid_capstyle="butt")
        if w in measured:  # classical from the measurement on
            for dy in (-0.045, 0.045):
                ax.plot([end, X1], [-w + dy, -w + dy], color=MUTED, lw=1.0, zorder=1)
        ax.text(X0 - 0.15, -w, wires[w], ha="right", va="center", fontsize=10.5, color=INK)
    for kind, col, w, power in ops:
        if kind in ("H", "X", "Z"):
            box(ax, col, -w, kind if power is None else rf"${kind}^{{{power}}}$")
        elif kind == "CX":
            c, tg = w
            ax.plot([col, col], [-c, -tg], color=INK, lw=1.3, zorder=2)
            ax.add_patch(Circle((col, -c), 0.085, fc=INK, ec=INK, zorder=3))
            ax.add_patch(Circle((col, -tg), 0.2, fc="white", ec=INK, lw=1.3, zorder=3))
            ax.plot([col - 0.2, col + 0.2], [-tg, -tg], color=INK, lw=1.3, zorder=4)
            ax.plot([col, col], [-tg - 0.2, -tg + 0.2], color=INK, lw=1.3, zorder=4)
        elif kind == "M":
            box(ax, col, -w, "", face=INK)
            ax.add_patch(Arc((col, -w - 0.12), 0.36, 0.36, theta1=0, theta2=180, color="white", lw=1.3, zorder=4))
            ax.plot([col, col + 0.17], [-w - 0.12, -w + 0.14], color="white", lw=1.3, zorder=4)
        elif kind in ("CCX", "CCZ"):
            c, tg = w
            for dx in (-0.04, 0.04):
                ax.plot([col + dx, col + dx], [-c, -tg + BOX / 2], color=MUTED, lw=1.0, zorder=2)
            ax.add_patch(Circle((col, -c), 0.085, fc=MUTED, ec=MUTED, zorder=3))
            box(ax, col, -tg, kind[-1])
    left = X0
    for k, (col, lines) in enumerate(stages):
        last = k == len(stages) - 1
        if not last:
            ax.plot([col, col], [0.55, -(n - 1) - 0.55], color=AXIS, lw=1.1, ls=(0, (4, 3)), zorder=0)
        right = X1 if last else col
        ax.text((left + right) / 2, -(n - 1) - 0.72, "\n".join(lines), ha="center", va="top", fontsize=8.3,
                color=INK2, linespacing=1.25)
        left = col
    ax.text(X0 - LEFT + 0.1, 0.78, circuit["title"], ha="left", va="bottom", fontsize=10.5, fontweight="bold", color=INK)
    ax.set_xlim(X0 - LEFT, X1 + RIGHT)
    ax.set_ylim(-(rows_of_wires - 1) - LABELS, TOP)
    ax.set_aspect("equal")
    ax.axis("off")


def figure(circuits, rows, cols, name):
    """Panels on a grid. A row is as tall as its tallest circuit, so the gates have one size everywhere."""
    unit = PANEL_IN / (X1 + RIGHT - X0 + LEFT)
    wires = [max(len(c["wires"]) for c in circuits[r * cols:(r + 1) * cols]) for r in range(rows)]
    heights = [(w - 1 + LABELS + TOP) * unit for w in wires]
    fig = plt.figure(figsize=(PANEL_IN * cols, sum(heights)), dpi=200)
    grid = fig.add_gridspec(rows, cols, height_ratios=heights, left=0, right=1, top=1, bottom=0, wspace=0, hspace=0)
    for k, circuit in enumerate(circuits):
        draw(fig.add_subplot(grid[k // cols, k % cols]), circuit, wires[k // cols])
    fig.savefig(out / name)
    plt.close(fig)
    print("saved", name)


figure([DENSE, TELEPORT], 1, 2, "ov_fig1_pair_two_ways.png")

sys.exit(0 if all(results) else 1)
