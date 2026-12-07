# Two bits per qubit, under noise and under attack · code

This folder accompanies the article [*Two bits per qubit, under noise and under attack*](https://ratiolabs.eu/research/two-bits-per-qubit-under-noise-and-under-attack/) (also [on Medium](https://medium.com/@ratiolabsEU/two-bits-per-qubit-under-noise-and-under-attack-e420c9885169)), Communication 1 of the project [Quantum Communication and Quantum Money](../README.md). It follows superdense coding under depolarising and dephasing noise, correlated two-bit errors under classical forward error correction (extended Golay code with and without interleaving), and eavesdropping on two-way direct-communication protocols.

## Scripts

| Script | What it does | Checks |
|---|---|---|
| [`c1_sdp.py`](c1_sdp.py) | Semidefinite programs: the eavesdropper's best guess on ping-pong as a function of the detection probability `d`, with one bit (control in `Z`) and two bits (control in `Z, X` and in `Z, X, Y`), written as a two-step tester (quantum comb). Before solving, it checks the comb formulas against a direct state-vector run of one attack. Writes [`data/c1_sdp.json`](data/c1_sdp.json) | — |
| [`c1_runs.py`](c1_runs.py) | Sampled runs with fixed seeds: superdense coding through depolarising noise (50,000 pairs per noise level), 672-bit frames with the extended Golay code `[24, 12, 8]` (400 frames per point and layout), the four attacks on the two-step protocol, and the Pauli-probe attack on ping-pong run as a circuit (2,000 control and 2,000 message runs per value of `d`). Writes [`data/c1_runs.json`](data/c1_runs.json) | — |
| [`c1_check.py`](c1_check.py) | Plain-NumPy recomputation of the closed forms and exact probabilities quoted in the article: density-matrix mutual information, threshold `p = 0.189` and ratios up to `3`, bit-error correlation (`2p/3` marginal, `p/3` joint), exact Golay syndrome enumeration and 672-bit frame survival in both layouts, the one-bit and two-bit Pauli-probe curves, the zero-Bob-error return step, and the `Z` probe that a control in `Z` alone does not see. It then checks what `c1_sdp.py` and `c1_runs.py` wrote: the optima against the Pauli-probe forms, and every sampled count inside a 99.9% interval around its exact value | 39 |
| [`c1_figures.py`](c1_figures.py) | Draws the two figures of the article from the closed forms and the files in [`data/`](data/) | — |

`c1_check.py` and `c1_figures.py` use NumPy (and matplotlib for the figures); `c1_runs.py` uses NumPy; `c1_sdp.py` uses NumPy and CVXPY with the Clarabel solver, and SCS once as a second solver. No script imports another.

## Data

[`data/c1_sdp.json`](data/c1_sdp.json) and [`data/c1_runs.json`](data/c1_runs.json) are written by `c1_sdp.py` and `c1_runs.py`, and kept here so that the checks and the figures can be run on their own. `reproduce.py` writes them again.

The optima of the semidefinite programs match the Pauli-probe forms to within `3 × 10⁻⁷` (one bit) and `2 × 10⁻⁸` (two bits), and a second solver (SCS) gives the same two-bit optima at `d = 0.2` to five decimals. At `d = 0` the solver reports the two-bit optima as inaccurate (`0.2509` and `0.2505`, where the exact value is `1/4`), and the article says so. The sampled counts depend on NumPy's random generator: the stored files were made with NumPy 2.2.6, and another version may give other counts, which `c1_check.py` checks against the same intervals.

## Where each result comes from

Most of what this folder computes is found in the published literature. This table says where each piece comes from. Among the papers we read, we did not find two observations made here; they are marked in the table. If we find either elsewhere, we will add the reference.

| Result | Status |
|---|---|
| Superdense coding (two bits per qubit with a shared entangled pair) | Published: Bennett, Wiesner, *Phys. Rev. Lett.* 69 (1992) 2881. Reproduced here |
| Entanglement-assisted depolarising capacity `2 − h(p) − p log₂ 3` and high-noise enhancement limit `d + 1 = 3` | Published: Bennett, Shor, Smolin, Thapliyal, *Phys. Rev. Lett.* 83 (1999) 3081; Bose, Plenio, Vedral, *J. Mod. Opt.* 47 (2000) 291; Shadman et al., *New J. Phys.* 12 (2010) 073042. Recomputed here |
| Unassisted classical capacity `1 − h(2p/3)` of the depolarising channel | Published: King, *IEEE Trans. Inf. Theory* 49 (2003) 221. Recomputed here |
| Threshold `p = 0.189` (`1 − 4p/3 = 0.7476`, `4p/3 = 0.252`) where superdense coding falls to one bit | Published: Bruß et al., *Int. J. Quantum Inf.* 4 (2006) 415; Shadman et al., *New J. Phys.* 12 (2010) 073042. Recomputed here |
| Correlated two-bit errors (`p/3` joint) and interleaving across codewords for repetition, Hamming and Golay codes | Published: Sadlier, Humble, *Quantum Meas. Quantum Metrol.* 3 (2016) 1. Exact 672-bit Golay frame probabilities computed here, and sampled frames simulated |
| Ping-pong (1 bit, `Z` control), Holevo information `h(d)`, equivalent guessing probability `1/2 + √(d(1 − d))` | Published: Boström, Felbinger, *Phys. Rev. Lett.* 89 (2002) 187902. Recomputed here with our own quantum-comb semidefinite program, and the attack run as a circuit |
| Two-step direct communication protocol, Cai denial-of-service attack, and Wójcik loss attack | Published: Deng, Long, Liu, *Phys. Rev. A* 68 (2003) 042317; Cai, *Phys. Rev. Lett.* 91 (2003) 109801; Wójcik, *Phys. Rev. Lett.* 90 (2003) 157901. Four attacks on the two-step protocol simulated here; Wójcik loss attack noted as outside the no-loss model |
| With four operations, a control in `Z` alone misses a measurement in `Z` on both legs, which tells `{I, Z}` from `{X, Y}` | Published: Deng, Long, Liu, *Phys. Rev. A* 68 (2003) 042317. Checked here with a `Z` probe and with the semidefinite program |
| Two-bit ping-pong with `Z, X` control (`d = 3/8` entropy bound) and control in more than two mutually unbiased bases | Published: Cai, Li, *Phys. Rev. A* 69 (2004) 054301; Zawadzki, Puchała, Miszczak, *Quantum Inf. Process.* 12 (2013) 569 |
| Quantum-comb formulation of two-step strategies with memory | Published: Chiribella, D'Ariano, Perinotti, *Phys. Rev. A* 80 (2009) 022339. Used in `c1_sdp.py` |
| Optimal guessing probability of an eavesdropper on two-bit ping-pong as a function of control detection `d`, comparing `Z, X` against `Z, X, Y` control | Observation 1. Not found in the papers we read |
| Pauli-mixture attack form (and its zero-Bob-error controlled inverse on the return leg) that attains the semidefinite-program optimum in both cases | Observation 2. Not found in the papers we read |

"Not found" is a statement about what we read, not about the whole literature. For the two observations above we read in full: Boström & Felbinger (2002), Cai & Li (2004), Deng, Long & Liu (2003), Wójcik (2003), Cai (2003), Vasiliu (2011), and Zawadzki, Puchała & Miszczak (2013). Three related sources we could not read in full, and we do not cite them for any specific claim:

- C. Boyd et al. (2015), non-binary codes for superdense coding: abstract only.
- P. Zawadzki (2012), ping-pong protocol security: abstract only.
- M. Pavičić (2013), ping-pong security note: not located in full text.

## Reproduce

From this folder:

```sh
python -m venv .venv
.venv/bin/pip install -r requirements.txt      # Python 3.10 or later
.venv/bin/python reproduce.py
# On Windows: .venv\Scripts\pip install -r requirements.txt and .venv\Scripts\python reproduce.py
```

`reproduce.py` runs `c1_sdp.py`, `c1_runs.py`, `c1_check.py` and `c1_figures.py` in that order, writes the data files and the figures again, and writes what each script prints to `results/`. It takes under a minute. Each script can also be run on its own. The logs of our own run are in [`results/`](results/). All random seeds are fixed.

Everything was run on classical simulators. Nothing in this folder was run on quantum hardware.

## Layout

| Path | What it is |
|---|---|
| [`c1_sdp.py`](c1_sdp.py) | Semidefinite programs of the eavesdropper's best guess on ping-pong |
| [`c1_runs.py`](c1_runs.py) | Sampled runs with fixed seeds |
| [`c1_check.py`](c1_check.py) | Plain-NumPy check of the numbers and bounds quoted in the article (39 checks) |
| [`c1_figures.py`](c1_figures.py) | Draws the two figures of the article |
| [`reproduce.py`](reproduce.py) | Runs the four scripts and writes their logs to `results/` |
| [`data/`](data/) | What `c1_sdp.py` and `c1_runs.py` wrote |
| [`figures/`](figures/) | The two figures of the article |
| [`results/`](results/) | Logs of our run of `reproduce.py` |

## How this work is done

This is a review and a reproducible lab built on published work, not a report of new results. AI assistance was used to write the numerical and circuit code (Python). RatioLabs takes responsibility for the content.

The code, scripts and run logs that produce the numbers and figures of the article are in this folder.

Statements about what a paper contains were checked against the paper itself; where we could only read an abstract or a bibliographic record, we do not cite the paper for a specific claim.

## References

The references of the article *Two bits per qubit, under noise and under attack*:

- C. H. Bennett, P. W. Shor, J. A. Smolin, A. V. Thapliyal, "Entanglement-assisted classical capacity of noisy quantum channels", *Phys. Rev. Lett.* 83, 3081 (1999). DOI `10.1103/PhysRevLett.83.3081`, arXiv `quant-ph/9904023`.
- C. H. Bennett, S. J. Wiesner, "Communication via one- and two-particle operators on Einstein–Podolsky–Rosen states", *Phys. Rev. Lett.* 69, 2881 (1992). DOI `10.1103/PhysRevLett.69.2881`.
- S. Bose, M. B. Plenio, V. Vedral, "Mixed state dense coding and its relation to entanglement measures", *J. Mod. Opt.* 47, 291 (2000). DOI `10.1080/09500340008244043`, arXiv `quant-ph/9810025`.
- K. Boström, T. Felbinger, "Deterministic secure direct communication using entanglement", *Phys. Rev. Lett.* 89, 187902 (2002). DOI `10.1103/PhysRevLett.89.187902`, arXiv `quant-ph/0209040`.
- D. Bruß, M. Lewenstein, A. Sen(De), U. Sen, G. M. D'Ariano, C. Macchiavello, "Dense coding with multipartite quantum states", *Int. J. Quantum Inf.* 4, 415 (2006). DOI `10.1142/S0219749906001888`, arXiv `quant-ph/0507146`.
- Q.-Y. Cai, "The 'ping-pong' protocol can be attacked without eavesdropping", *Phys. Rev. Lett.* 91, 109801 (2003). DOI `10.1103/PhysRevLett.91.109801`, arXiv `quant-ph/0402052`.
- Q.-Y. Cai, B.-W. Li, "Improving the capacity of the Boström–Felbinger protocol", *Phys. Rev. A* 69, 054301 (2004). DOI `10.1103/PhysRevA.69.054301`, arXiv `quant-ph/0311168`.
- G. Chiribella, G. M. D'Ariano, P. Perinotti, "Theoretical framework for quantum networks", *Phys. Rev. A* 80, 022339 (2009). DOI `10.1103/PhysRevA.80.022339`, arXiv `0904.4483`.
- F.-G. Deng, G. L. Long, X.-S. Liu, "Two-step quantum direct communication protocol using the Einstein–Podolsky–Rosen pair block", *Phys. Rev. A* 68, 042317 (2003). DOI `10.1103/PhysRevA.68.042317`, arXiv `quant-ph/0308173`.
- C. King, "The capacity of the quantum depolarizing channel", *IEEE Trans. Inf. Theory* 49, 221 (2003). DOI `10.1109/TIT.2002.806153`, arXiv `quant-ph/0204172`.
- R. J. Sadlier, T. S. Humble, "Superdense coding interleaved with forward error correction", *Quantum Meas. Quantum Metrol.* 3, 1 (2016). DOI `10.1515/qmetro-2016-0001`, arXiv `1601.06321`.
- Z. Shadman, H. Kampermann, C. Macchiavello, D. Bruß, "Optimal super dense coding over noisy quantum channels", *New J. Phys.* 12, 073042 (2010). DOI `10.1088/1367-2630/12/7/073042`, arXiv `1004.5573`.
- A. Wójcik, "Eavesdropping on the 'ping-pong' quantum communication protocol", *Phys. Rev. Lett.* 90, 157901 (2003). DOI `10.1103/PhysRevLett.90.157901`, arXiv `quant-ph/0211199`.
- P. Zawadzki, Z. Puchała, J. A. Miszczak, "Increasing the security of the ping-pong protocol by using many mutually unbiased bases", *Quantum Inf. Process.* 12, 569 (2013). DOI `10.1007/s11128-012-0403-x`, arXiv `1201.3230`.

## Contact

info@ratiolabs.eu

## License

Code in this folder is licensed under the Apache License, Version 2.0. See [LICENSE](../LICENSE).

Copyright 2026 [RatioLabs](https://www.ratiolabs.eu)
