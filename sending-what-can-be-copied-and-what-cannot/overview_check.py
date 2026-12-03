"""Check of the numbers quoted in the overview article, "Sending what can be copied, and what cannot".

Plain NumPy. Does not import the lab packages. The optima of two semidefinite programs of the
labs of the series are read from data/stored_optima.json, only to compare them with a closed formula.

Usage: python overview_check.py [<path to stored_optima.json>]
"""
import json
import sys
from math import asin, log2, pi, sin, sqrt
from pathlib import Path

import numpy as np

rng = np.random.default_rng(20261202)
I2 = np.eye(2)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / sqrt(2)
PAULIS = {"00": I2, "01": X, "10": Z, "11": Z @ X}
ket0 = np.array([1, 0], dtype=complex)
ket1 = np.array([0, 1], dtype=complex)
bell = (np.kron(ket0, ket0) + np.kron(ket1, ket1)) / sqrt(2)  # |Phi+>, order (A, B)

results = []


def check(name, value, expected, tol):
    ok = abs(value - expected) <= tol
    results.append(ok)
    print(f"[{'ok' if ok else 'FAIL'}] {name}: {value:.12g} (expected {expected:.12g}, tol {tol:g})")


def h2(x):
    return 0.0 if x in (0.0, 1.0) else -x * log2(x) - (1 - x) * log2(1 - x)


def ptrace_keep(rho, keep, dims):
    """Partial trace of a density matrix, keeping the listed subsystems."""
    n = len(dims)
    t = rho.reshape(dims + dims)
    removed = 0
    for q in range(n):
        if q in keep:
            continue
        ax = q - removed
        t = np.trace(t, axis1=ax, axis2=ax + (n - removed))
        removed += 1
    d = int(np.prod([dims[q] for q in keep]))
    return t.reshape(d, d)


# ---------------------------------------------------------------- 1. superdense coding
print("1. Superdense coding")
states = {m: np.kron(P, I2) @ bell for m, P in PAULIS.items()}
gram = np.array([[abs(np.vdot(a, b)) for b in states.values()] for a in states.values()])
check("four encoded states are orthonormal (max |G - I|)", np.max(np.abs(gram - np.eye(4))), 0.0, 1e-12)
worst = 0.0
for m, s in states.items():
    rho_a = ptrace_keep(np.outer(s, s.conj()), [0], [2, 2])
    worst = max(worst, np.max(np.abs(rho_a - I2 / 2)))
check("travelling qubit is I/2 for every message (max dev)", worst, 0.0, 1e-12)

# ---------------------------------------------------------------- 2. teleportation
print("2. Teleportation")
dev_p, dev_f, dev_mix = 0.0, 0.0, 0.0
bell_basis = {
    "00": (np.kron(ket0, ket0) + np.kron(ket1, ket1)) / sqrt(2),
    "01": (np.kron(ket0, ket1) + np.kron(ket1, ket0)) / sqrt(2),
    "10": (np.kron(ket0, ket0) - np.kron(ket1, ket1)) / sqrt(2),
    "11": (np.kron(ket0, ket1) - np.kron(ket1, ket0)) / sqrt(2),
}
for _ in range(200):
    v = rng.normal(size=2) + 1j * rng.normal(size=2)
    psi = v / np.linalg.norm(v)
    full = np.kron(psi, bell).reshape(4, 2)  # (unknown ⊗ Alice half) x Bob half
    bob_avg = np.zeros((2, 2), dtype=complex)
    for m, b in bell_basis.items():
        amp = b.conj() @ full  # unnormalised state of Bob's qubit
        p = float(np.vdot(amp, amp).real)
        dev_p = max(dev_p, abs(p - 0.25))
        bob = amp / sqrt(p)
        bob_avg += p * np.outer(bob, bob.conj())
        fixed = PAULIS[m].conj().T @ bob
        dev_f = max(dev_f, abs(1 - abs(np.vdot(psi, fixed)) ** 2))
    dev_mix = max(dev_mix, np.max(np.abs(bob_avg - I2 / 2)))
check("each of the four outcomes has probability 1/4 (max dev, 200 random states)", dev_p, 0.0, 1e-12)
check("fidelity 1 after the correction (max dev)", dev_f, 0.0, 1e-12)
check("Bob's qubit without the two bits is I/2 (max dev)", dev_mix, 0.0, 1e-12)

# ---------------------------------------------------------------- 3. linear-optics figure
print("3. Three distinguishable messages")
check("log2(3)", log2(3), 1.5849625007, 1e-9)

# ---------------------------------------------------------------- 4. the shared trade-off
print("4. Trade-off between conjugate bases: g(x) = 1/2 + sqrt(x(1-x))")
plus, minus = H @ ket0, H @ ket1


def g(x):
    return 0.5 + sqrt(x * (1 - x))


# 4a. attained by one projective measurement in an intermediate basis
dev = 0.0
for x in np.linspace(0.0, 0.5, 51):
    alpha = 2 * asin(sqrt(x))  # Bloch angle of the measurement axis, from |+> towards |0>
    axis = np.cos(alpha / 2) * plus + np.sin(alpha / 2) * minus
    x_err = 1 - abs(np.vdot(plus, axis)) ** 2   # error when the outcome is reported as the X value
    z_guess = abs(np.vdot(ket0, axis)) ** 2     # success when the same outcome is used as the Z guess
    dev = max(dev, abs(x_err - x), abs(z_guess - g(x)))
check("intermediate-basis measurement gives (x, g(x)) (max dev, 51 points)", dev, 0.0, 1e-12)

# 4b. fixed point: allowed error equals error left
x_star = 0.5 - 1 / sqrt(8)
check("fixed point 1 - g(x*) = x* at x* = 1/2 - 1/sqrt(8)", 1 - g(x_star), x_star, 1e-12)
check("x* equals sin^2(pi/8)", sin(pi / 8) ** 2, x_star, 1e-12)
check("x* equals 1 - F with F = 1/2 + sqrt(1/8) (Bruss et al. 2000)", 1 - (0.5 + sqrt(1 / 8)), x_star, 1e-12)
print(f"    x* = {x_star:.6f}")
_t = np.linspace(0, pi, 20001)
check("measure a qubit in one basis and send what was found: fidelity averaged over all states", float(np.trapezoid((np.cos(_t / 2) ** 4 + np.sin(_t / 2) ** 4) * np.sin(_t) / 2, _t)), 2 / 3, 1e-8)
check("fidelity that leaves an error x*: 1 - x* = (1 + 1/sqrt(2))/2", 1 - x_star, (1 + 1 / sqrt(2)) / 2, 1e-12)

# 4c. the optima stored by the labs of the series
stored_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "data" / "stored_optima.json"
stored = json.loads(stored_path.read_text(encoding="utf-8"))
rows = stored["pingpong_one_bit"]
d_sdp = max(abs(r["p_guess_sdp"] - g(r["d_max"])) for r in rows)
print(f"    ping-pong, one bit: {len(rows)} values of d from {rows[0]['d_max']} to {rows[-1]['d_max']}")
check("ping-pong SDP optimum vs g(d) (max abs diff)", d_sdp, 0.0, 1e-5)
rows = stored["certified_deletion_one_qubit"]
d_sdp = max(abs(r["sdp_z_guess"] - g(r["delta_x"])) for r in rows)
print(f"    certified deletion, one qubit: {len(rows)} values of delta from {rows[0]['delta_x']} to {rows[-1]['delta_x']}")
check("deletion SDP optimum vs g(delta) (max abs diff)", d_sdp, 0.0, 1e-5)

# ---------------------------------------------------------------- 5. three cases of Holevo's bound
print("5. Holevo quantity chi = S(rho) - sum p_i S(rho_i), in bits, in three cases")


def entropy(rho):
    ev = np.linalg.eigvalsh(rho)
    ev = ev[ev > 1e-14]
    return float(-np.sum(ev * np.log2(ev)))


def chi(states):
    """Holevo quantity of an ensemble of pure states with equal probabilities."""
    rho = sum(np.outer(s, s.conj()) for s in states) / len(states)
    return entropy(rho)  # S of a pure state is 0


# (a) qubits sent, no shared entanglement
for n in (1, 2, 3, 4):
    check(f"(a) the 2^{n} orthogonal states of {n} qubit(s): chi", chi(list(np.eye(2**n, dtype=complex))), n, 1e-12)
plus, minus = (ket0 + ket1) / sqrt(2), (ket0 - ket1) / sqrt(2)
check("(a) the four states |0>, |1>, |+>, |-> of one qubit (two bits written): chi", chi([ket0, ket1, plus, minus]), 1, 1e-12)
# measuring in |0>,|1>: the bit is read when that basis was used (half of the time), nothing otherwise
joint = np.zeros((4, 2))
for k, s in enumerate([ket0, ket1, plus, minus]):
    joint[k] = [abs(s[0]) ** 2 / 4, abs(s[1]) ** 2 / 4]
px, py = joint.sum(axis=1), joint.sum(axis=0)
mutual = float(sum(joint[i, j] * log2(joint[i, j] / (px[i] * py[j])) for i in range(4) for j in range(2) if joint[i, j] > 0))
check("(a) those four states measured in |0>,|1>: mutual information", mutual, 0.5, 1e-12)

# (b) shared pair, nothing sent
worst = 0.0
for P in PAULIS.values():
    s = np.kron(P, I2) @ bell
    worst = max(worst, np.max(np.abs(ptrace_keep(np.outer(s, s.conj()), [1], [2, 2]) - I2 / 2)))
check("(b) Bob's half of the pair is I/2 whatever Alice does (max dev over the four operations)", worst, 0.0, 1e-12)
bob_states = [ptrace_keep(np.outer(np.kron(P, I2) @ bell, (np.kron(P, I2) @ bell).conj()), [1], [2, 2]) for P in PAULIS.values()]
chi_b = entropy(sum(bob_states) / 4) - sum(entropy(r) for r in bob_states) / 4
check("(b) chi of what Bob holds when nothing is sent", chi_b, 0.0, 1e-12)

# (c) qubits sent, with shared pairs
check("(c) the four states of superdense coding, one qubit sent: chi", chi([np.kron(P, I2) @ bell for P in PAULIS.values()]), 2, 1e-12)
two = [np.kron(a, b) for a in [np.kron(P, I2) @ bell for P in PAULIS.values()] for b in [np.kron(P, I2) @ bell for P in PAULIS.values()]]
check("(c) two pairs, two qubits sent (four qubits reach Bob): chi", chi(two), 4, 1e-12)

# ---------------------------------------------------------------- 6. no perfect copier
print("6. A device that copies |0> and |1> does not copy |+>")
plus2 = np.kron(plus, plus)
check("it sends |+> to the entangled pair (overlap with the pair)", abs(np.vdot(bell, (np.kron(ket0, ket0) + np.kron(ket1, ket1)) / sqrt(2))) ** 2, 1.0, 1e-12)
check("overlap of that output with two copies of |+>", abs(np.vdot(plus2, bell)) ** 2, 0.5, 1e-12)

# ---------------------------------------------------------------- 7. teleportation through a depolarised pair
print("7. Teleportation through a pair with depolarising noise p on Bob's half")
Y = 1j * X @ Z
dev_dep, dev_z = 0.0, 0.0
for p_err in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5):
    for _ in range(40):
        v = rng.normal(size=2) + 1j * rng.normal(size=2)
        psi = v / np.linalg.norm(v)
        for kind in ("dep", "z"):
            errs = [(1 - p_err, I2)] + ([(p_err / 3, E) for E in (X, Y, Z)] if kind == "dep" else [(p_err, Z)])
            out = np.zeros((2, 2), dtype=complex)
            for w, E in errs:
                full = np.kron(psi, np.kron(I2, E) @ bell).reshape(4, 2)
                for m, b in bell_basis.items():
                    amp = PAULIS[m].conj().T @ (b.conj() @ full)
                    out += w * np.outer(amp, amp.conj())
            f = float(np.vdot(psi, out @ psi).real)
            if kind == "dep":
                dev_dep = max(dev_dep, abs(f - (1 - 2 * p_err / 3)))
            else:
                zexp = float(np.vdot(psi, Z @ psi).real)
                dev_z = max(dev_z, abs(f - (1 - p_err * (1 - zexp ** 2))))
check("fidelity is 1 - 2p/3 for every state (max dev, 6 noise levels x 40 states)", dev_dep, 0.0, 1e-12)
check("with Z errors only the fidelity depends on the state: 1 - p(1 - <Z>^2) (max dev)", dev_z, 0.0, 1e-12)
check("noise at which 1 - 2p/3 = 2/3", 0.5, 3 * (1 - 2 / 3) / 2, 1e-12)
check("noise at which 1 - 2p/3 = (1 + 1/sqrt(2))/2: p = 3 x*/2", 3 * x_star / 2, 0.219669914110, 1e-10)

print()
print(f"{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
