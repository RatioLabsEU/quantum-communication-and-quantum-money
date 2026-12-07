"""Independent check of the numbers quoted in Communication 1.

Plain NumPy; imports nothing from the other scripts of this folder. It recomputes the
closed forms and exact probabilities quoted in the article, and compares with them what
c1_sdp.py and c1_runs.py wrote to data/.

Usage: python c1_check.py
"""
import itertools
import json
import sys
from math import comb, log2, sqrt
from pathlib import Path

import numpy as np

results = []


def check(name, value, expected, tol):
    ok = abs(value - expected) <= tol
    results.append(ok)
    print(f"[{'ok' if ok else 'FAIL'}] {name}: {value:.10g} (expected {expected:.10g}, tol {tol:g})")


def h2(x):
    return 0.0 if x <= 0.0 or x >= 1.0 else -x * log2(x) - (1 - x) * log2(1 - x)


I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
Y = 1j * X @ Z
PAULI = [I2, X, Z, Y]
k0, k1 = np.array([1, 0], dtype=complex), np.array([0, 1], dtype=complex)
phi = (np.kron(k0, k0) + np.kron(k1, k1)) / sqrt(2)
BELL = [np.kron(P, I2) @ phi for P in PAULI]  # the four states Bob has to tell apart


def mutual_information(trans):
    """Mutual information (bits) of a channel matrix with uniform inputs."""
    n = trans.shape[0]
    joint = trans / n
    py = joint.sum(axis=0)
    mi = 0.0
    for i in range(n):
        for j in range(trans.shape[1]):
            if joint[i, j] > 0:
                mi += joint[i, j] * log2(joint[i, j] / ((1 / n) * py[j]))
    return mi


def sdc_transition(p, kind="depolarizing"):
    """Encode with a Pauli, send Alice's qubit through the noisy channel, Bell-measure."""
    if kind == "depolarizing":
        kraus = [(1 - p, I2), (p / 3, X), (p / 3, Y), (p / 3, Z)]
    else:
        kraus = [(1 - p, I2), (p, Z)]
    t = np.zeros((4, 4))
    for m, s in enumerate(BELL):
        rho = np.outer(s, s.conj())
        out = sum(w * np.kron(K, I2) @ rho @ np.kron(K, I2).conj().T for w, K in kraus)
        for r, b in enumerate(BELL):
            t[m, r] = float(np.real(b.conj() @ out @ b))
    return t


def one_way_transition(p):
    """One bit in the Z basis through the same depolarising channel."""
    t = np.zeros((2, 2))
    for m, s in enumerate((k0, k1)):
        rho = np.outer(s, s.conj())
        out = (1 - p) * rho + (p / 3) * sum(K @ rho @ K.conj().T for K in (X, Y, Z))
        t[m] = [float(np.real(out[0, 0])), float(np.real(out[1, 1]))]
    return t


# ------------------------------------------------------------------ 1. capacity under noise
print("1. Superdense coding through a depolarising channel")
dev = 0.0
for p in np.linspace(0.0, 0.75, 16):
    closed = 2 - h2(p) - p * log2(3) if p > 0 else 2.0
    dev = max(dev, abs(mutual_information(sdc_transition(p)) - closed))
    dev = max(dev, abs(mutual_information(one_way_transition(p)) - (1 - h2(2 * p / 3))))
check("density-matrix mutual information vs the two closed forms (max dev, 16 values of p)", dev, 0.0, 1e-12)

lo, hi = 0.0, 0.5
for _ in range(80):
    mid = (lo + hi) / 2
    if 2 - h2(mid) - mid * log2(3) > 1:
        lo = mid
    else:
        hi = mid
p_star = (lo + hi) / 2
check("p* where the mutual information equals one bit", p_star, 0.18928962, 5e-9)
print(f"    1 - p* = {1 - p_star:.6f}   4p*/3 = {4 * p_star / 3:.6f}")

for p, want in ((0.02, 2.035), (0.25, 2.264), (0.65, 2.776)):
    ratio = (2 - h2(p) - p * log2(3)) / (1 - h2(2 * p / 3))
    check(f"ratio superdense / one-way at p = {p}", ratio, want, 5e-4)
for eps in (1e-2, 1e-3, 1e-4):
    p = 0.75 - eps
    print(f"    ratio at p = 3/4 - {eps:g}: {(2 - h2(p) - p * log2(3)) / (1 - h2(2 * p / 3)):.6f}")
p = 0.75 - 1e-4
check("ratio close to p = 3/4", (2 - h2(p) - p * log2(3)) / (1 - h2(2 * p / 3)), 3.0, 1e-3)

dev = max(abs(mutual_information(sdc_transition(p, "dephasing")) - (2 - h2(p))) for p in (0.05, 0.15, 0.3, 0.5))
check("dephasing: mutual information vs 2 - h(p) (max dev)", dev, 0.0, 1e-12)
check("dephasing at p = 1/2", mutual_information(sdc_transition(0.5, "dephasing")), 1.0, 1e-12)

# bit errors of the two decoded bits, and how often both are wrong
t = sdc_transition(0.05)
labels = [(0, 0), (0, 1), (1, 0), (1, 1)]  # (b0, b1) for I, X, Z, Y
b0 = sum(t[0, r] for r in range(4) if labels[r][0])
b1 = sum(t[0, r] for r in range(4) if labels[r][1])
both = t[0, 3]
check("error rate of each decoded bit at p = 0.05 is 2p/3", b0, 2 * 0.05 / 3, 1e-12)
check("same for the other bit", b1, 2 * 0.05 / 3, 1e-12)
check("both bits wrong together with probability p/3", both, 0.05 / 3, 1e-12)
print(f"    if the two errors were independent: {(2 * 0.05 / 3) ** 2:.6f}; actual: {both:.6f}")

# ------------------------------------------------------------------ 2. frames and codes
print("2. Frame survival with the extended Golay code [24, 12, 8]")
res = {0, 1, 3, 4, 5, 9}
circ = np.array([[1 if ((j - i) % 11) in res else 0 for j in range(11)] for i in range(11)], dtype=np.uint8)
B = np.ones((12, 12), dtype=np.uint8)
B[:11, :11] = circ
B[11, 11] = 0
G = np.hstack([np.eye(12, dtype=np.uint8), B])
Hm = np.hstack([B.T, np.eye(12, dtype=np.uint8)])
assert not ((G @ Hm.T) % 2).any()
cw = (np.array(list(itertools.product((0, 1), repeat=12)), dtype=np.uint8) @ G) % 2
wts = cw.sum(axis=1)
check("minimum distance of the code built here", int(wts[wts > 0].min()), 8, 0)

col = np.array([sum(int(Hm[r, c]) << r for r in range(12)) for c in range(24)], dtype=np.int64)
lut = np.full(4096, -1, dtype=np.int64)  # syndrome -> error mask of weight <= 3
lut[0] = 0
for w in (1, 2, 3):
    for cols in itertools.combinations(range(24), w):
        s = 0
        e = 0
        for c in cols:
            s ^= int(col[c])
            e |= 1 << c
        lut[s] = e

# the decoder corrects every pattern of weight <= 3; the pipeline rejects a frame as soon as
# one codeword is uncorrectable, and a miscorrected codeword has a wrong payload, so a frame
# survives exactly when every codeword has at most 3 errors
masks, wts3 = [], []
for w in range(4):
    for cols in itertools.combinations(range(24), w):
        e = sum(1 << c for c in cols)
        s = 0
        for c in cols:
            s ^= int(col[c])
        assert lut[s] == e
        masks.append(e)
        wts3.append(w)
masks = np.array(masks, dtype=np.int64)
wts3 = np.array(wts3, dtype=np.int64)
check("patterns of weight <= 3, each with its own syndrome", len(masks), 2325, 0)
bad4 = 0
for cols in itertools.combinations(range(24), 4):
    s = 0
    for c in cols:
        s ^= int(col[c])
    bad4 += int(lut[s] >= 0)
check("patterns of weight 4 that the decoder would miscorrect instead of flagging", bad4, 0, 0)


def popcount(a):
    out = np.zeros(a.shape, dtype=np.int64)
    for c in range(24):
        out += (a >> c) & 1
    return out


# one codeword on 12 consecutive pairs (bits 2i, 2i+1): a pair is hit with probability p,
# in one of three equally likely ways (first bit, second bit, both)
pairs_nz = np.zeros(masks.shape, dtype=np.int64)
for i in range(12):
    pairs_nz += ((masks >> (2 * i)) & 3) != 0


def block_same_pairs(p):
    return float(((1 - p) ** (12 - pairs_nz) * (p / 3) ** pairs_nz).sum())


def two_blocks_split(p):
    """Two codewords on the same 24 pairs, one on the first bits and one on the second bits.

    For a fixed pattern e0 on the first codeword, a pair inside supp(e0) costs p/3 whatever the
    second bit is; a pair outside costs 1-p or p/3. Sum over all accepted (e0, e1).
    """
    total, a, b = 0.0, 1 - p, p / 3
    for start in range(0, len(masks), 256):
        e0 = masks[start:start + 256, None]
        w0 = wts3[start:start + 256, None]
        outside = popcount(masks[None, :] & ~e0)
        total += float((b ** (w0 + outside) * a ** (24 - w0 - outside)).sum())
    return total


print("    frame of 56 codewords on 672 pairs; exact survival")
print("    p       no code (336 pairs)  same pairs   split pairs   ratio")
table = {}
for p in (0.005, 0.01, 0.02, 0.03, 0.05, 0.08):
    same, split = block_same_pairs(p) ** 56, two_blocks_split(p) ** 28
    table[p] = (same, split)
    print(f"    {p:<6}  {(1 - p) ** 336:.6f}             {same:.6f}     {split:.6f}      {split / same:.3f}")
check("no code at p = 0.01: (1 - p)^336", 0.99 ** 336, 0.0341527, 5e-8)
print(f"    no code at p = 0.05: (1 - p)^336 = {0.95 ** 336:.2e}")
# independent marginal: with split pairs each codeword sees 24 independent flips of probability 2p/3
q = 2 * 0.05 / 3
marg = sum(comb(24, k) * q ** k * (1 - q) ** (24 - k) for k in range(4))
print(f"    p = 0.05: one codeword survives with probability {marg:.6f} (split) and {block_same_pairs(0.05):.6f} (same pairs)")

# ------------------------------------------------------------------ 3. eavesdropping on ping-pong
print("3. Ping-pong: Pauli probes")


def golden_argmax(f, a, b, it=200):
    g = (sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    for _ in range(it):
        if f(c) < f(d):
            a, c = c, d
            d = a + g * (b - a)
        else:
            b, d = d, c
            c = b - g * (b - a)
    return (a + b) / 2


def golden_max(f, a, b, it=200):
    return f(golden_argmax(f, a, b, it))


def one_bit(d):
    return 0.5 * (sqrt(1 - d) + sqrt(d)) ** 2


def two_bit_zxy(d):
    return 0.25 * (sqrt(1 - 1.5 * d) + 3 * sqrt(d / 2)) ** 2


def two_bit_zx(d):
    # weights (wI, wX, wZ, wY) = (1 - 2a - b, a, a, b); detection (wX + wZ + 2 wY)/2 = a + b = d
    return golden_max(lambda a: 0.25 * (sqrt(max(0.0, 1 - 2 * a - (d - a))) + 2 * sqrt(a) + sqrt(d - a)) ** 2, 0.0, d)


def two_bit_zx_general(d, n=400):
    # same, without assuming wX = wZ: grid over (wX, wZ), wY fixed by the constraint
    best = 0.0
    for wx in np.linspace(0, 2 * d, n):
        wz = np.linspace(0, 2 * d - wx, n)
        wy = d - (wx + wz) / 2
        wi = 1 - wx - wz - wy
        v = np.where((wy >= 0) & (wi >= 0),
                     0.25 * (np.sqrt(np.clip(wi, 0, None)) + sqrt(wx) + np.sqrt(wz) + np.sqrt(np.clip(wy, 0, None))) ** 2, 0)
        best = max(best, float(v.max()))
    return best


check("one bit, Z control: (sqrt(1-d) + sqrt(d))^2 / 2 equals 1/2 + sqrt(d(1-d)) at d = 0.25",
      one_bit(0.25), 0.5 + sqrt(0.25 * 0.75), 1e-12)
# two equally likely pure states with overlap c = 1 - 2d: best guess (1 + sqrt(1 - c^2))/2, Holevo h((1 + c)/2)
dd = 0.25
cc = 1 - 2 * dd
check("overlap 1 - 2d gives the guessing probability 1/2 + sqrt(d(1-d))", 0.5 * (1 + sqrt(1 - cc * cc)), one_bit(dd), 1e-12)
check("and the Holevo information h(d) of Bostrom and Felbinger, at d = 0.25", h2((1 + cc) / 2), h2(dd), 1e-12)
print(f"    h(0.25) = {h2(0.25):.6f}")
check("two bits: guess 1/4 with no detection allowed, both controls", two_bit_zxy(0.0), 0.25, 1e-12)
check("two bits, Z/X control: certainty needs d = 1/2", two_bit_zx(0.5 - 1e-12), 1.0, 1e-5)
check("two bits, Z/X/Y control: certainty needs d = 1/2", two_bit_zxy(0.5), 1.0, 1e-12)
print(f"    two bits, Z/X control at d = 3/8: {two_bit_zx(0.375):.6f}")
d5 = 2 * 0.05 / 3
print(f"    detection rate caused by honest depolarising noise p = 0.05 in any basis: {d5:.6f}")
print(f"    best guess at that tolerance: one bit {one_bit(d5):.4f}; two bits {two_bit_zx(d5):.4f} (Z/X), {two_bit_zxy(d5):.4f} (Z/X/Y)")
check("two bits, Z/X control: assuming wX = wZ loses nothing (d = 0.2, grid)", two_bit_zx_general(0.2), two_bit_zx(0.2), 2e-5)

# Controlled return-leg uncomputation: V = sum_Q sqrt(w_Q) Q_t x |Q>_E on the way out,
# U_ret = sum_Q Q_t^\dagger x |Q><Q|_E on the way back -> exact SDP optimum with zero Bob error.
_pi_z = np.diag([0.0, 1.0, 1.0, 0.0]).astype(complex)
_kp, _km = (k0 + k1) / sqrt(2), (k0 - k1) / sqrt(2)
_pi_x = np.outer(np.kron(_kp, _km), np.kron(_kp, _km).conj()) + np.outer(np.kron(_km, _kp), np.kron(_km, _kp).conj())
_kpi, _kmi = (k0 + 1j * k1) / sqrt(2), (k0 - 1j * k1) / sqrt(2)
_pi_y = np.outer(np.kron(_kpi, _kpi), np.kron(_kpi, _kpi).conj()) + np.outer(np.kron(_kmi, _kmi), np.kron(_kmi, _kmi).conj())
_U_ret = np.zeros((16, 16), dtype=complex)
for _qi, _Q in enumerate(PAULI):
    _pe = np.zeros((4, 4), dtype=complex)
    _pe[_qi, _qi] = 1.0
    _U_ret += np.kron(np.kron(I2, _Q.conj().T), _pe)
_BELL_T = [np.kron(I2, P) @ phi for P in PAULI]


def _verify_zero_bob_error(weights, msg_indices, ctrl_pis):
    psi_fwd = np.zeros(16, dtype=complex)
    for qi, Q in enumerate(PAULI):
        e = np.zeros(4, dtype=complex)
        e[qi] = 1.0
        psi_fwd += sqrt(max(0.0, weights[qi])) * np.kron(np.kron(I2, Q) @ phi, e)
    d_obs = sum(float(np.real(psi_fwd.conj() @ np.kron(pi, np.eye(4)) @ psi_fwd)) for pi in ctrl_pis) / len(ctrl_pis)
    max_bob_err = 0.0
    eve_probs = []
    for m in msg_indices:
        Pm = PAULI[m]
        psi_after = _U_ret @ (np.kron(np.kron(I2, Pm), np.eye(4)) @ psi_fwd)
        proj_bob = np.kron(np.outer(_BELL_T[m], _BELL_T[m].conj()), np.eye(4))
        max_bob_err = max(max_bob_err, abs(1.0 - float(np.real(psi_after.conj() @ proj_bob @ psi_after))))
        em = np.zeros(4, dtype=complex)
        if len(msg_indices) == 2:
            em[0] = 1.0 / sqrt(2)
            em[1] = (1.0 if m == 0 else -1.0) / sqrt(2)
        else:
            for qi, Q in enumerate(PAULI):
                em[qi] = (1.0 if np.allclose(Pm @ Q, Q @ Pm) else -1.0) / 2.0
        eve_probs.append(float(np.real(psi_after.conj() @ np.kron(np.eye(4), np.outer(em, em.conj())) @ psi_after)))
    return d_obs, max_bob_err, sum(eve_probs) / len(eve_probs)


_d1_grid = (0.0, 0.05, 0.10, 0.15, 0.25, 0.35, 0.50)
_d2_grid = (0.0, 0.05, 0.10, 0.20, 0.25, 0.35, 0.50)
_b1, _g1, _c1 = 0.0, 0.0, 0.0
for _d in _d1_grid:
    _do, _be, _ge = _verify_zero_bob_error([1 - _d, _d, 0.0, 0.0], (0, 2), (_pi_z,))
    _c1, _b1, _g1 = max(_c1, abs(_do - _d)), max(_b1, _be), max(_g1, abs(_ge - one_bit(_d)))
check("one bit, controlled-inverse Pauli return: Bob message error (7 values of d)", _b1, 0.0, 1e-12)
check("one bit, controlled-inverse Pauli return: matches control d and optimal guess", max(_c1, _g1), 0.0, 1e-10)

_b2x, _g2x, _c2x = 0.0, 0.0, 0.0
for _d in _d2_grid:
    if _d == 0.0:
        _a, _b = 0.0, 0.0
    elif _d == 0.5:
        _a, _b = 0.25, 0.25
    else:
        _a = golden_argmax(lambda a: 0.25 * (sqrt(max(0.0, 1 - 2 * a - (_d - a))) + 2 * sqrt(a) + sqrt(_d - a)) ** 2, 0.0, _d)
        _b = _d - _a
    _do, _be, _ge = _verify_zero_bob_error([max(0.0, 1 - 2 * _a - _b), _a, _a, _b], (0, 1, 2, 3), (_pi_z, _pi_x))
    _c2x, _b2x, _g2x = max(_c2x, abs(_do - _d)), max(_b2x, _be), max(_g2x, abs(_ge - two_bit_zx(_d)))
check("two bits, Z/X controlled-inverse Pauli return: Bob message error (7 values of d)", _b2x, 0.0, 1e-12)
check("two bits, Z/X controlled-inverse Pauli return: matches control d and optimal guess", max(_c2x, _g2x), 0.0, 1e-10)

_b2y, _g2y, _c2y = 0.0, 0.0, 0.0
for _d in _d2_grid:
    _do, _be, _ge = _verify_zero_bob_error([max(0.0, 1 - 1.5 * _d), _d / 2, _d / 2, _d / 2], (0, 1, 2, 3), (_pi_z, _pi_x, _pi_y))
    _c2y, _b2y, _g2y = max(_c2y, abs(_do - _d)), max(_b2y, _be), max(_g2y, abs(_ge - two_bit_zxy(_d)))
check("two bits, Z/X/Y controlled-inverse Pauli return: Bob message error (7 values of d)", _b2y, 0.0, 1e-12)
check("two bits, Z/X/Y controlled-inverse Pauli return: matches control d and optimal guess", max(_c2y, _g2y), 0.0, 1e-10)

# Four operations with a control in Z only: a Z probe (weight 1/2) tells {I, Z} from {X, Y},
# the control never sees it, and Bob's message arrives intact (Deng, Long and Liu, 2003, make the point)
_dz, _bz, _gz = _verify_zero_bob_error([0.5, 0.0, 0.5, 0.0], (0, 1, 2, 3), (_pi_z,))
check("two bits, Z control only: Z probe unseen, both bits named with probability 1/2, Bob error 0 (max dev)",
      max(abs(_dz), _bz, abs(_gz - 0.5)), 0.0, 1e-12)

here = Path(__file__).resolve().parent
sdp = json.loads((here / "data" / "c1_sdp.json").read_text(encoding="utf-8"))
runs = json.loads((here / "data" / "c1_runs.json").read_text(encoding="utf-8"))


def wilson(k, n, z=3.2905267):
    """99.9% interval for a proportion k/n."""
    ph = k / n
    den = 1 + z * z / n
    mid = (ph + z * z / (2 * n)) / den
    half = z * sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def outside(k, n, q):
    """Distance from the expected rate q to the 99.9% interval of k/n (0 if inside)."""
    lo, hi = wilson(k, n)
    return max(lo - q, q - hi, 0.0)


# ------------------------------------------------------------------ 4. semidefinite programs
print("4. Semidefinite programs of c1_sdp.py against the Pauli probes of this script")
print(f"    comb formulas against a direct run, largest difference: guess {sdp['formula_check']['guess']:.1e}, "
      f"detection {sdp['formula_check']['detection']:.1e}")
check("one bit: optimum vs 1/2 + sqrt(d(1-d)) (max diff, 7 values of d)",
      max(abs(r["p_guess"] - one_bit(r["d"])) for r in sdp["one_bit_z"]), 0.0, 1e-6)
inner_zx = [r for r in sdp["two_bits_zx"] if 0 < r["d"] < 0.5]
inner_zxy = [r for r in sdp["two_bits_zxy"] if 0 < r["d"] < 0.5]
check(f"two bits, Z/X control: optimum vs best Pauli probe ({len(inner_zx)} values of d, max diff)",
      max(abs(r["p_guess"] - two_bit_zx(r["d"])) for r in inner_zx), 0.0, 1e-6)
check(f"two bits, Z/X/Y control: optimum vs equal-weight Pauli probe ({len(inner_zxy)} values of d, max diff)",
      max(abs(r["p_guess"] - two_bit_zxy(r["d"])) for r in inner_zxy), 0.0, 1e-6)
check("two bits, both controls: optimum at d = 1/2 (min over the two)",
      min(r["p_guess"] for r in sdp["two_bits_zx"] + sdp["two_bits_zxy"] if r["d"] == 0.5), 1.0, 1e-6)
check("two bits, Z control only, d = 0: optimum 1/2, one bit for free", sdp["two_bits_z_only_d0"]["p_guess"], 0.5, 1e-5)
z0 = [r for r in sdp["two_bits_zx"] if r["d"] == 0][0]
y0 = [r for r in sdp["two_bits_zxy"] if r["d"] == 0][0]
print(f"    at d = 0 the solver returns Z/X {z0['p_guess']:.6f} ({z0['status']}), Z/X/Y {y0['p_guess']:.6f} "
      f"({y0['status']}); exact value 0.25")
print(f"    second solver (SCS) at d = 0.2: Z/X {sdp['second_solver_scs_d02']['two_bits_zx']:.5f}, "
      f"Z/X/Y {sdp['second_solver_scs_d02']['two_bits_zxy']:.5f}")
print("    d      Z/X       Z/X/Y     difference")
for d in (0.05, 0.10, 0.20, 0.25, 0.35):
    print(f"    {d:<5}  {two_bit_zx(d):.6f}  {two_bit_zxy(d):.6f}  {two_bit_zx(d) - two_bit_zxy(d):.6f}")
grid = np.linspace(0.001, 0.499, 499)
diffs = np.array([two_bit_zx(d) - two_bit_zxy(d) for d in grid])
print(f"    largest difference on a fine grid: {diffs.max():.6f} at d = {grid[diffs.argmax()]:.3f}")

# ------------------------------------------------------------------ 5. sampled runs
print("5. Sampled runs of c1_runs.py: 99.9% intervals around the exact values")
worst = 0.0
for r in runs["superdense"]:
    worst = max(worst, outside(r["symbol_errors"], r["n"], r["p"]))
    if abs(r["p"] - p_star) < 1e-6:
        print(f"    p = {r['p']:.4f}: {r['symbol_errors']:,} of {r['n']:,} symbols wrong, expected {r['n'] * r['p']:,.1f}")
check(f"superdense coding: symbol errors of the {len(runs['superdense'])} noise levels inside (max distance)", worst, 0.0, 1e-12)
exact = {"no code": lambda q: (1 - q) ** 336, "same codeword": lambda q: block_same_pairs(q) ** 56,
         "split": lambda q: two_blocks_split(q) ** 28}
worst = 0.0
for r in runs["frames"]:
    q = exact[r["layout"]](r["p"]) if r["p"] > 0 else 1.0
    worst = max(worst, outside(r["intact"], r["n"], q))
    if r["p"] == 0.05:
        print(f"    p = 0.05, {r['layout']}: {r['intact']} of {r['n']} frames intact, exact {q:.6f}")
check(f"frames: intact counts of the {len(runs['frames'])} points inside (max distance)", worst, 0.0, 1e-12)

ts = runs["two_step"]
print("    two-step protocol (table of section 3.1); in brackets, the expected rate")
print("    sessions stopped at the first check:", [a for a, r in ts.items() if r["stopped"]])
cells = [
    ("measure the first sequence", ("first_check",), 0.25, "first check wrong"),
    ("replace the first sequence", ("first_check",), 0.5, "first check wrong"),
    ("replace the first sequence", ("had_it_gone_on", "eavesdropper_names"), 1.0, "had the session gone on: both bits named"),
    ("replace the first sequence", ("had_it_gone_on", "second_check"), 0.0, "had the session gone on: second check wrong"),
    ("measure the second sequence", ("first_check",), 0.0, "first check wrong"),
    ("measure the second sequence", ("second_check",), 0.5, "second check wrong"),
    ("measure the second sequence", ("eavesdropper_names",), 0.25, "both bits named"),
    ("measure the second sequence", ("bob_wrong",), 0.5, "Bob's pairs wrong"),
    ("random error on half of the second sequence", ("first_check",), 0.0, "first check wrong"),
    ("random error on half of the second sequence", ("second_check",), 0.5, "second check wrong"),
    ("random error on half of the second sequence", ("bob_wrong",), 0.5, "Bob's pairs wrong"),
]
worst = 0.0
for att, path, q, label in cells:
    c = ts[att]
    for key in path:
        c = c[key]
    k, n = c
    lo, hi = wilson(k, n)
    worst = max(worst, outside(k, n, q))
    print(f"    {att}, {label}: {k:,} of {n:,} ({q:g}); 99.9% interval [{lo:.4f}, {hi:.4f}]")
check(f"two-step: the {len(cells)} counts of the table and text inside (max distance)", worst, 0.0, 1e-12)

worst, bob, points = 0.0, 0, 0
expected_guess = {"one_bit_z": one_bit, "two_bits_zx": two_bit_zx, "two_bits_zxy": two_bit_zxy}
for key, rows in runs["pingpong"].items():
    for r in rows:
        points += 1
        k, n = r["control_detected"]
        worst = max(worst, outside(k, n, r["d"]))
        blind = 0.5 if key == "one_bit_z" else 0.25
        k, n = r["eavesdropper_names"]
        worst = max(worst, outside(k, n, expected_guess[key](r["d"]) if r["d"] > 0 else blind))
        bob += r["bob_wrong"][0]
check(f"ping-pong attack circuits: detections and guesses of the {points} points inside (max distance)", worst, 0.0, 1e-12)
check("ping-pong attack circuits: Bob's wrong message runs, all points", bob, 0, 0)

print()
print(f"{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
