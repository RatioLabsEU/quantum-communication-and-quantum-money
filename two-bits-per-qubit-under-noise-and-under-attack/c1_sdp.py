"""Semidefinite programs of Communication 1: the eavesdropper's best guess on ping-pong.

Bob prepares |Phi+> = (|00> + |11>)/sqrt2, keeps one qubit (h) and sends the other (t) to
Alice. The eavesdropper acts on t on its way to Alice, keeps a quantum memory, and after
Alice's operation acts again on the returning qubit and measures. Such a two-step strategy
is a quantum comb (Chiribella, D'Ariano and Perinotti, 2009): operators T_g >= 0, one per
guess g, on (t in, t out, t back) with

    sum_g T_g = C (x) I,   Tr_{t out} C = I,

where C is the Choi operator of the first step. Every probability is linear in (T_g, C), so
the best guess with a detection probability of at most d in the control runs is a
semidefinite program. The program constrains only the control runs: it says nothing about
the state forwarded to Bob in the message runs.

Writes data/c1_sdp.json and prints what it finds. Requires NumPy and CVXPY (Clarabel).
Usage: python c1_sdp.py
"""
import json
import math
from pathlib import Path

import cvxpy as cp
import numpy as np

HERE = Path(__file__).resolve().parent
I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.diag([1, -1]).astype(complex)
Y = np.array([[0, -1j], [1j, 0]])
ONE_BIT = [I2, Z]               # Alice sends 0 as I and 1 as Z
TWO_BITS = [I2, X, Z, Y]        # Alice sends two bits with the four Pauli operations

# error projectors of a control run on (h, t), for |Phi+>: outcomes agree in Z and in X,
# and are opposite in Y
P_ERR = {
    "Z": (np.eye(4) - np.kron(Z, Z)).real / 2,
    "X": (np.eye(4) - np.kron(X, X)).real / 2,
    "Y": (np.eye(4) + np.kron(Y, Y)).real / 2,
}


def choi_vector(P):
    """|P>> = sum_k |k> (x) P|k>, the Choi vector of the unitary P (t out -> t back)."""
    return sum(np.kron(np.eye(2)[k], P @ np.eye(2)[k]) for k in range(2))


def guess_operator(P):
    """Operator R with p(guess g | Alice applied P) = Tr[S_g R], where S_g = T_g^T.

    In the message runs the eavesdropper receives half of |Phi+>, whose state is I/2; Bob's
    qubit does not enter her guess.
    """
    v = choi_vector(P)
    return np.kron(I2 / 2, np.outer(v, v.conj()))


def best_guess(d, ops, bases, solver="CLARABEL"):
    """Largest average probability of naming Alice's operation, detection <= d."""
    K = len(ops)
    S = [cp.Variable((8, 8), hermitian=True) for _ in range(K)]   # S_g = T_g^T on (t in, t out, t back)
    D = cp.Variable((4, 4), hermitian=True)                       # D = C^T on (t in, t out)
    cons = [s >> 0 for s in S] + [D >> 0]
    cons += [sum(S) == cp.kron(D, I2), cp.partial_trace(D, [2, 2], axis=1) == I2]
    # in a control run the state of (h, t out) is C/2; the error projectors are real and symmetric
    detection = sum(cp.real(cp.trace(D @ P_ERR[b])) / 2 for b in bases) / len(bases)
    cons += [detection <= d]
    objective = sum(cp.real(cp.trace(S[m] @ guess_operator(P))) for m, P in enumerate(ops)) / K
    prob = cp.Problem(cp.Maximize(objective), cons)
    prob.solve(solver=solver)
    return float(prob.value), prob.status


def check_formulas():
    """Compare the comb formulas with a direct state-vector run of one concrete attack.

    The attack: on the way out, Pauli Q on t with amplitude sqrt(w_Q), recorded in a 4-level
    memory M; on the way back, Q undone, controlled by M; then M is measured. Returns the
    largest difference in the guess probabilities and in the three detection rates.
    """
    rng = np.random.default_rng(1)
    w = rng.dirichlet(np.ones(4))
    V = sum(math.sqrt(w[q]) * np.kron(Q, np.eye(4)[:, [q]]) for q, Q in enumerate(TWO_BITS))  # (t out, M) <- t in
    CV = sum(np.kron(np.outer(np.eye(2)[i], np.eye(2)[j]), np.outer(V[:, i], V[:, j].conj()))
             for i in range(2) for j in range(2))                                            # Choi of V on (t in, t out, M)
    U = sum(np.kron(Q.conj().T, np.diag(np.eye(4)[q])) for q, Q in enumerate(TWO_BITS))     # return step on (t back, M)

    def sign(P, Q):
        return 1 if np.allclose(Q.conj().T @ P @ Q, P) else -1

    phi = np.zeros(4, dtype=complex)
    phi[0] = phi[3] = 1 / math.sqrt(2)
    worst = 0.0
    for g, Pg in enumerate(TWO_BITS):
        e = np.array([sign(Pg, Q) for Q in TWO_BITS], dtype=complex) / 2
        Pi = U.conj().T @ np.kron(I2, np.outer(e, e.conj())) @ U                             # POVM element on (t back, M)
        T = np.einsum("abMxyN,cMzN->abcxyz", CV.reshape(2, 2, 4, 2, 2, 4), Pi.T.reshape(2, 4, 2, 4)).reshape(8, 8)
        for P in TWO_BITS:
            formula = np.trace(T.T @ guess_operator(P)).real
            st = np.kron(I2, V) @ phi                                                         # (h, t out, M)
            st = np.kron(np.kron(I2, P), np.eye(4)) @ st
            st = np.kron(I2, U) @ st
            direct = np.vdot(st, np.kron(np.eye(4), np.outer(e, e.conj())) @ st).real
            worst = max(worst, abs(formula - direct))
    C1 = np.einsum("abMxyM->abxy", CV.reshape(2, 2, 4, 2, 2, 4)).reshape(4, 4)
    expected = {"Z": w[1] + w[3], "X": w[2] + w[3], "Y": w[1] + w[2]}
    worst_det = max(abs(np.trace(C1 / 2 @ P_ERR[b]).real - expected[b]) for b in "ZXY")
    return worst, worst_det


if __name__ == "__main__":
    print("Comb formulas against a direct state-vector run of one attack")
    dg, dd = check_formulas()
    print(f"    largest difference: guess {dg:.1e}, detection {dd:.1e}")

    out = {"solver": "CLARABEL", "cvxpy": cp.__version__, "formula_check": {"guess": dg, "detection": dd}}
    print("One bit, control in Z")
    rows = []
    for d in (0.0, 0.05, 0.10, 0.15, 0.25, 0.35, 0.50):
        v, st = best_guess(d, ONE_BIT, "Z")
        rows.append({"d": d, "p_guess": v, "status": st})
        print(f"    d = {d:<5} best guess {v:.8f}   ({st})")
    out["one_bit_z"] = rows

    for key, bases, label in (("two_bits_zx", "ZX", "Z and X"), ("two_bits_zxy", "ZXY", "Z, X and Y")):
        print(f"Two bits, control in {label}")
        rows = []
        for d in (0.0, 0.05, 0.10, 0.20, 0.25, 0.35, 0.375, 0.50):
            v, st = best_guess(d, TWO_BITS, bases)
            rows.append({"d": d, "p_guess": v, "status": st})
            print(f"    d = {d:<5} best guess {v:.8f}   ({st})")
        out[key] = rows

    v, st = best_guess(0.0, TWO_BITS, "Z")
    out["two_bits_z_only_d0"] = {"d": 0.0, "p_guess": v, "status": st}
    print(f"Two bits, control in Z only, d = 0: best guess {v:.8f}   ({st})")

    v, st = best_guess(0.2, TWO_BITS, "ZX", solver="SCS")
    v2, st2 = best_guess(0.2, TWO_BITS, "ZXY", solver="SCS")
    out["second_solver_scs_d02"] = {"two_bits_zx": v, "two_bits_zxy": v2}
    print(f"Second solver (SCS), two bits, d = 0.2: Z and X {v:.5f}, Z, X and Y {v2:.5f}")

    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "data" / "c1_sdp.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("saved data/c1_sdp.json")
