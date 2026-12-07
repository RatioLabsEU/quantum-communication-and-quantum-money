"""Sampled runs of Communication 1, with fixed seeds. NumPy only.

1. Superdense coding through depolarising noise: 50,000 pairs per noise level. Each pair is
   the state vector of an encoded Bell pair with a random Pauli error on the travelling
   qubit; Bob's Bell measurement is sampled from its probabilities.
2. Frames of 672 bits with the extended Golay code [24, 12, 8]: 400 frames per noise level
   and layout. Random data are encoded, carried two bits per pair, hit by Pauli errors
   (Z flips b0, X flips b1, Y both, as the state vectors of part 1 give), decoded with the
   syndrome table, and compared with what was sent. Layouts: no code on 336 pairs; both bits
   of a pair in one codeword; bits split, pair i carrying channel bits i and 672 + i, so that
   codewords go in couples on the same 24 pairs.
3. Two-step protocol (Deng, Long and Liu, 2003), four attacks, simulated pair by pair with
   state vectors: 2,000 pairs in the first check, 1,000 sample pairs in the second, 4,000
   message pairs. The session stops if any pair of the first check disagrees.
4. Ping-pong: the Pauli-probe attack of the article (section 3.3), run as a circuit with
   2,000 control and 2,000 message runs per value of d; one bit (control in Z) and two bits
   (control in Z and X, and in Z, X and Y).

Writes data/c1_runs.json and prints what it finds.
Usage: python c1_runs.py
"""
import itertools
import json
from math import log2, sqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEED = 20261207
rng_sd, rng_fr, rng_ts, rng_pp = [np.random.default_rng(s) for s in np.random.SeedSequence(SEED).spawn(4)]

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.diag([1, -1]).astype(complex)
Y = 1j * X @ Z
H = np.array([[1, 1], [1, -1]], dtype=complex) / sqrt(2)
PAULI = [I2, X, Z, Y]                      # index m: I, X, Z, Y; bits (b0, b1) = (0,0), (0,1), (1,0), (1,1)
BITS = [(0, 0), (0, 1), (1, 0), (1, 1)]
k0, k1 = np.eye(2, dtype=complex)
PHI = (np.kron(k0, k0) + np.kron(k1, k1)) / sqrt(2)
BELL = [np.kron(P, I2) @ PHI for P in PAULI]   # Alice's qubit first


def sample(probs, rng):
    """One outcome per row of a (n, k) array of probabilities."""
    c = np.cumsum(probs, axis=1)
    c[:, -1] = 1.0
    return (rng.random(len(probs))[:, None] > c).sum(axis=1)


def p_star():
    lo, hi = 0.0, 0.5
    h = lambda p: -p * log2(p) - (1 - p) * log2(1 - p)
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if 2 - h(mid) - mid * log2(3) > 1 else (lo, mid)
    return (lo + hi) / 2


# ------------------------------------------------------------------ 1. superdense coding
def superdense_runs(n=50_000):
    # probability of Bell outcome k for message m and error e, from the state vectors
    table = np.zeros((4, 4, 4))
    for m in range(4):
        for e, E in enumerate(PAULI):
            psi = np.kron(E, I2) @ BELL[m]
            table[m, e] = [abs(np.vdot(BELL[k], psi)) ** 2 for k in range(4)]
    rows = []
    for p in (0.0, 0.02, 0.05, 0.10, 0.15, p_star(), 0.25, 0.35, 0.50, 0.65, 0.75):
        m = rng_sd.integers(0, 4, n)
        e = rng_sd.choice(4, size=n, p=[1 - p, p / 3, p / 3, p / 3])
        k = sample(table[m, e], rng_sd)
        joint = np.zeros((4, 4))
        np.add.at(joint, (m, k), 1)
        joint /= n
        pm, pk = joint.sum(axis=1), joint.sum(axis=0)
        mi = sum(joint[i, j] * log2(joint[i, j] / (pm[i] * pk[j])) for i in range(4) for j in range(4) if joint[i, j] > 0)
        rows.append({"p": p, "n": n, "symbol_errors": int((k != m).sum()), "mi_empirical": mi})
    return rows


# ------------------------------------------------------------------ 2. Golay frames
res = {0, 1, 3, 4, 5, 9}
B = np.ones((12, 12), dtype=np.uint8)
B[:11, :11] = [[1 if ((j - i) % 11) in res else 0 for j in range(11)] for i in range(11)]
B[11, 11] = 0
G = np.hstack([np.eye(12, dtype=np.uint8), B])           # systematic generator: data first
Hm = np.hstack([B.T, np.eye(12, dtype=np.uint8)])
POW = 1 << np.arange(12)
LUT = np.full(4096, -1, dtype=np.int64)                  # syndrome -> error pattern of weight <= 3
LUT[0] = 0
for w in (1, 2, 3):
    for cols in itertools.combinations(range(24), w):
        e = np.zeros(24, dtype=np.uint8)
        e[list(cols)] = 1
        LUT[int(((Hm @ e) % 2) @ POW)] = int(e @ (1 << np.arange(24)))


def decode(words):
    """Syndrome decoding of an (..., 24) array; returns (data bits, flagged)."""
    syn = ((words @ Hm.T) % 2) @ POW
    pattern = LUT[syn]
    flagged = pattern < 0
    err = ((np.where(flagged, 0, pattern)[..., None] >> np.arange(24)) & 1).astype(np.uint8)
    return (words ^ err)[..., :12], flagged


def pair_errors(shape, p, rng):
    """Pauli error per pair, as flips of (b0, b1): Z flips b0, X flips b1, Y both."""
    e = rng.choice(4, size=shape, p=[1 - p, p / 3, p / 3, p / 3])
    return np.isin(e, (2, 3)).astype(np.uint8), np.isin(e, (1, 3)).astype(np.uint8)


def frame_runs(n=400):
    rows = []
    for p in (0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08):
        # no code: 672 data bits on 336 pairs
        data = rng_fr.integers(0, 2, (n, 672), dtype=np.uint8)
        f0, f1 = pair_errors((n, 336), p, rng_fr)
        got = data.copy()
        got[:, 0::2] ^= f0
        got[:, 1::2] ^= f1
        rows.append({"layout": "no code", "p": p, "n": n, "intact": int((got == data).all(axis=1).sum())})
        for layout in ("same codeword", "split"):
            data = rng_fr.integers(0, 2, (n, 56, 12), dtype=np.uint8)
            stream = ((data @ G) % 2).reshape(n, 1344)
            f0, f1 = pair_errors((n, 672), p, rng_fr)
            if layout == "same codeword":        # pair i carries channel bits 2i and 2i + 1
                stream[:, 0::2] ^= f0
                stream[:, 1::2] ^= f1
            else:                                # pair i carries channel bits i and 672 + i
                stream[:, :672] ^= f0
                stream[:, 672:] ^= f1
            out, flagged = decode(stream.reshape(n, 56, 24))
            intact = (~flagged).all(axis=1) & (out == data).all(axis=(1, 2))
            rows.append({"layout": layout, "p": p, "n": n, "intact": int(intact.sum())})
    return rows


# ------------------------------------------------------------------ 3. two-step protocol
def apply_1q(psi, U, q, nq):
    t = np.tensordot(U, psi.reshape([2] * nq), axes=([1], [q]))
    return np.moveaxis(t, 0, q).reshape(-1)


def measure_1q(psi, q, nq, basis, rng):
    """Measure qubit q in Z or X; returns (outcome, post-measurement state)."""
    if basis == "X":
        psi = apply_1q(psi, H, q, nq)
    t = psi.reshape([2] * nq)
    p0 = float(np.sum(np.abs(np.take(t, 0, axis=q)) ** 2))
    out = 0 if rng.random() < p0 else 1
    keep = np.zeros_like(t)
    idx = [slice(None)] * nq
    idx[q] = out
    keep[tuple(idx)] = t[tuple(idx)]
    psi = keep.reshape(-1) / np.linalg.norm(keep)
    if basis == "X":
        psi = apply_1q(psi, H, q, nq)
    return out, psi


def bell_measure(psi, rng):
    """Bell measurement of a two-qubit state; returns the index of P with outcome (P (x) I)|Phi+>."""
    probs = np.array([[abs(np.vdot(b, psi)) ** 2 for b in BELL]])
    return int(sample(probs / probs.sum(), rng)[0])


def first_check(make_pair, attack_first, n, rng):
    """n pairs of the first sequence: Bob measures his half in Z or X, Alice hers in the same basis."""
    wrong = 0
    for _ in range(n):
        psi = make_pair()
        psi = attack_first(psi)
        basis = "Z" if rng.random() < 0.5 else "X"
        b, psi = measure_1q(psi, 1, 2, basis, rng)
        a, psi = measure_1q(psi, 0, 2, basis, rng)
        wrong += int(a != b)
    return wrong


def two_step_runs(n1=2000, n2=1000, nm=4000):
    rng = rng_ts
    honest = lambda psi: psi
    out = {}

    # a) measure the first sequence in Z or X at random
    def measure_first(psi):
        return measure_1q(psi, 1, 2, "Z" if rng.random() < 0.5 else "X", rng)[1]
    w = first_check(lambda: PHI.copy(), measure_first, n1, rng)
    out["measure the first sequence"] = {"first_check": [w, n1], "stopped": w > 0}

    # b) replace the first sequence with halves of the eavesdropper's own pairs: Bob's qubit is
    # then uncorrelated with Alice's, whose partner the eavesdropper keeps
    def replace_first_check():
        wrong = 0
        for _ in range(n1):
            alice_pair, eve_pair = PHI.copy(), PHI.copy()      # (Alice, original) and (Eve's E1, Bob's E2)
            basis = "Z" if rng.random() < 0.5 else "X"
            b, _ = measure_1q(eve_pair, 1, 2, basis, rng)
            a, _ = measure_1q(alice_pair, 0, 2, basis, rng)
            wrong += int(a != b)
        return wrong
    w = replace_first_check()
    # had the session gone on: the eavesdropper Bell-measures Alice's encoded qubit with the
    # original partner, then encodes the result on her own pair, whose other half Bob holds
    named = bob_wrong = sample_wrong = 0
    for i in range(n2 + nm):
        m = int(rng.integers(0, 4))
        g = bell_measure(np.kron(PAULI[m], I2) @ PHI, rng)
        k = bell_measure(np.kron(PAULI[g], I2) @ PHI, rng)
        if i < n2:
            sample_wrong += int(k != m)
        else:
            named += int(g == m)
            bob_wrong += int(k != m)
    out["replace the first sequence"] = {"first_check": [w, n1], "stopped": w > 0,
                                         "had_it_gone_on": {"second_check": [sample_wrong, n2], "eavesdropper_names": [named, nm],
                                                            "bob_wrong": [bob_wrong, nm]}}

    # c) measure the second sequence in Z or X at random, and guess from the outcome
    w = first_check(lambda: PHI.copy(), honest, n1, rng)
    named = bob_wrong = sample_wrong = 0
    for i in range(n2 + nm):
        m = int(rng.integers(0, 4))
        psi = np.kron(PAULI[m], I2) @ PHI
        o, psi = measure_1q(psi, 0, 2, "Z" if rng.random() < 0.5 else "X", rng)
        guess = BITS.index((o, o))
        k = bell_measure(psi, rng)
        if i < n2:
            sample_wrong += int(k != m)
        else:
            named += int(guess == m)
            bob_wrong += int(k != m)
    out["measure the second sequence"] = {"first_check": [w, n1], "stopped": w > 0, "second_check": [sample_wrong, n2],
                                          "eavesdropper_names": [named, nm], "bob_wrong": [bob_wrong, nm]}

    # d) a random X, Y or Z error on half of the second sequence, without reading it
    w = first_check(lambda: PHI.copy(), honest, n1, rng)
    bob_wrong = sample_wrong = 0
    for i in range(n2 + nm):
        m = int(rng.integers(0, 4))
        psi = np.kron(PAULI[m], I2) @ PHI
        if rng.random() < 0.5:
            psi = np.kron(PAULI[int(rng.integers(1, 4))], I2) @ psi
        k = bell_measure(psi, rng)
        if i < n2:
            sample_wrong += int(k != m)
        else:
            bob_wrong += int(k != m)
    out["random error on half of the second sequence"] = {"first_check": [w, n1], "stopped": w > 0,
                                                          "second_check": [sample_wrong, n2], "bob_wrong": [bob_wrong, nm]}
    return out


# ------------------------------------------------------------------ 4. ping-pong attack circuits
SIGN = np.array([[1 if np.allclose(Q.conj().T @ P @ Q, P) else -1 for Q in PAULI] for P in PAULI])


def basis_states(b):
    if b == "Z":
        return [k0, k1]
    if b == "X":
        return [(k0 + k1) / sqrt(2), (k0 - k1) / sqrt(2)]
    return [(k0 + 1j * k1) / sqrt(2), (k0 - 1j * k1) / sqrt(2)]


def zx_weights(d):
    """Weights (I, X, Z, Y) of the best Pauli probe with control in Z and X: X and Z equal."""
    if d == 0:
        return np.array([1.0, 0.0, 0.0, 0.0])
    a = np.linspace(0, d, 200_001)
    g = (np.sqrt(np.clip(1 - 2 * a - (d - a), 0, None)) + 2 * np.sqrt(a) + np.sqrt(d - a)) ** 2
    a = a[np.argmax(g)]
    return np.array([1 - 2 * a - (d - a), a, a, d - a])


def pingpong_runs(n=2000):
    rows = {"one_bit_z": [], "two_bits_zx": [], "two_bits_zxy": []}
    for key, msgs, bases, grid in (("one_bit_z", (0, 2), "Z", (0.0, 0.05, 0.10, 0.15, 0.25, 0.35, 0.50)),
                                   ("two_bits_zx", (0, 1, 2, 3), "ZX", (0.0, 0.05, 0.10, 0.20, 0.25, 0.35, 0.50)),
                                   ("two_bits_zxy", (0, 1, 2, 3), "ZXY", (0.0, 0.05, 0.10, 0.20, 0.25, 0.35, 0.50))):
        for d in grid:
            if key == "one_bit_z":
                w = np.array([1 - d, d, 0.0, 0.0])
            elif key == "two_bits_zx":
                w = zx_weights(d)
            else:
                w = np.array([1 - 1.5 * d, d / 2, d / 2, d / 2])
            w = np.clip(w, 0, None)
            # outbound: Pauli Q on the travelling qubit t, amplitude sqrt(w_Q), recorded in M
            fwd = sum(np.sqrt(w[q]) * np.kron(np.kron(I2, Q) @ PHI, np.eye(4)[q]) for q, Q in enumerate(PAULI))
            # control runs: Alice measures t and Bob h in the same basis, chosen at random
            detected = 0
            bs = rng_pp.choice(list(bases), size=n)
            for b in bases:
                v = basis_states(b)
                probs = np.array([[np.linalg.norm(np.kron(np.kron(v[x].conj(), v[y].conj()), np.eye(4)) @ fwd) ** 2
                                   for x in (0, 1) for y in (0, 1)]])          # outcomes (Bob h, Alice t)
                nb = int((bs == b).sum())
                out = sample(np.repeat(probs / probs.sum(), nb, axis=0), rng_pp)
                same = np.isin(out, (0, 3))
                detected += int((~same).sum() if b in "ZX" else same.sum())   # |Phi+>: equal in Z, X; opposite in Y
            # message runs: Alice applies P_m; the eavesdropper undoes her Pauli, controlled by M,
            # and measures M in the basis that tells Alice's operations apart; Bob Bell-measures
            U = sum(np.kron(np.kron(I2, Q.conj().T), np.diag(np.eye(4)[q])) for q, Q in enumerate(PAULI))
            ms = rng_pp.choice(list(msgs), size=n)
            named = bob_wrong = 0
            for m in msgs:
                psi = U @ (np.kron(np.kron(I2, PAULI[m]), np.eye(4)) @ fwd)
                eve_basis = [SIGN[g] / 2.0 for g in msgs] if len(msgs) == 4 else \
                    [np.array([1, 1, 0, 0]) / sqrt(2), np.array([1, -1, 0, 0]) / sqrt(2)]
                pe = np.array([[np.linalg.norm(np.kron(np.eye(4), e.conj()[None, :]) @ psi) ** 2 for e in eve_basis]])
                pb = np.array([[np.linalg.norm(np.kron(BELL[k].conj()[None, :], np.eye(4)) @ psi) ** 2 for k in range(4)]])
                nm = int((ms == m).sum())
                g = sample(np.repeat(pe / pe.sum(), nm, axis=0), rng_pp)
                k = sample(np.repeat(pb / pb.sum(), nm, axis=0), rng_pp)
                named += int((np.array(msgs)[g] == m).sum())
                bob_wrong += int((k != m).sum())
            rows[key].append({"d": d, "weights_IXZY": [float(x) for x in w], "control_detected": [detected, n],
                              "eavesdropper_names": [named, n], "bob_wrong": [bob_wrong, n]})
    return rows


if __name__ == "__main__":
    out = {"seed": SEED}
    print("1. Superdense coding, 50,000 pairs per noise level")
    out["superdense"] = superdense_runs()
    for r in out["superdense"]:
        print(f"    p = {r['p']:.6f}: {r['symbol_errors']:,} symbols wrong (expected {r['n'] * r['p']:,.1f}), "
              f"information {r['mi_empirical']:.4f} bits")
    print("2. Frames of 672 bits, 400 per point")
    out["frames"] = frame_runs()
    for r in out["frames"]:
        print(f"    {r['layout']:<14} p = {r['p']:<6} {r['intact']:>3} of {r['n']} intact")
    print("3. Two-step protocol")
    out["two_step"] = two_step_runs()
    for name, r in out["two_step"].items():
        print(f"    {name}: {json.dumps(r)}")
    print("4. Ping-pong, Pauli-probe attack, 2,000 control and 2,000 message runs per point")
    out["pingpong"] = pingpong_runs()
    for key, rows in out["pingpong"].items():
        for r in rows:
            print(f"    {key:<13} d = {r['d']:<5} detected {r['control_detected'][0]:>4}, "
                  f"named {r['eavesdropper_names'][0]:>4}, Bob wrong {r['bob_wrong'][0]}")
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "data" / "c1_runs.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("saved data/c1_runs.json")
