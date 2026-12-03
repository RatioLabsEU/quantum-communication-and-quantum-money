# Sending what can be copied, and what cannot · code

This folder accompanies the article [*Sending what can be copied, and what cannot*](https://ratiolabs.eu/research/sending-what-can-be-copied-and-what-cannot/) (also [on Medium](https://medium.com/@ratiolabsEU/sending-what-can-be-copied-and-what-cannot-33f8a480e5ab)), the overview of the project [Quantum Communication and Quantum Money](../README.md). The article gives the pieces that the series reasons with (how much can be read from a quantum state, why it cannot be copied, and one entangled pair used in two directions) and shows where its two parts meet.

The article is a review, and its code is short. One script computes the numbers that are checked in this folder. The other two draw its figures and check what they show.

## Scripts

| Script | What it does | Checks |
|---|---|---|
| [`overview_check.py`](overview_check.py) | Superdense coding and teleportation on state vectors; the three cases of Holevo's bound (qubits sent with and without shared entanglement, and entanglement alone); the trade-off g(x) = 1/2 + √(x(1 − x)) between two conjugate bases and its fixed point 1/2 − 1/√8; a device that copies |0⟩ and |1⟩ applied to |+⟩; teleportation through a pair with depolarising noise | 30 |
| [`overview_curve.py`](overview_curve.py) | Draws the curve g(x) with the stored optima, and the fidelity 1 − 2p/3 with its two benchmarks | 4 |
| [`overview_figures.py`](overview_figures.py) | The two circuits of the first figure, superdense coding and teleportation. Each is written once, as a list of operations. The same list is drawn and executed, so the circuit that is checked is the one in the figure | 3 |

All three use NumPy; the two that draw also use matplotlib. None imports any other code of the project.

## The stored optima

The article says that two optimisations over all strategies, one for an eavesdropper on a direct-communication protocol and one for the receiver of a ciphertext with certified deletion, return the same curve g(x). Those optimisations are semidefinite programs that belong to later articles of the series, and their code will be in the folders of those articles. Their results are copied in [`data/stored_optima.json`](data/stored_optima.json) so that this folder runs on its own, and `overview_check.py` compares them with the closed formula: seven values of x from 0 to 1/2 in the first problem and nine from 0 to 0.4 in the second.

## Where each result comes from

Everything computed in this folder is found in the published literature. The article cites each source next to the statement it supports.

| Result | Source |
|---|---|
| Information that a measurement can extract, χ = S(ρ) − Σ pᵢ S(ρᵢ) | Holevo, *Probl. Inf. Transm.* 9(3) (1973) 177. Computed here for the three cases |
| Shared entanglement doubles the classical capacity of a noiseless quantum channel | Bennett, Shor, Smolin, Thapliyal, *Phys. Rev. Lett.* 83 (1999) 3081 |
| Superdense coding | Bennett, Wiesner, *Phys. Rev. Lett.* 69 (1992) 2881. Reproduced here |
| Teleportation | Bennett, Brassard, Crépeau, Jozsa, Peres, Wootters, *Phys. Rev. Lett.* 70 (1993) 1895. Reproduced here |
| Fidelity 1 − 2p/3 of teleportation through a pair with depolarising noise | Horodecki, Horodecki, Horodecki, *Phys. Rev. A* 60 (1999) 1888; Bowen, Bose, *Phys. Rev. Lett.* 87 (2001) 267901. Recomputed here |
| Fidelity 2/3 without entanglement | Popescu, *Phys. Rev. Lett.* 72 (1994) 797 |
| Threshold (1 + 1/√2)/2 for tokens that tolerate noise | Pastawski, Yao, Jiang, Lukin, Cirac, *Proc. Natl. Acad. Sci.* 109 (2012) 16079 |
| No operation copies an unknown state | Wootters, Zurek, *Nature* 299 (1982) 802; Dieks, *Phys. Lett. A* 92 (1982) 271 |
| Error 1/2 − 1/√8 of the best copies of four states on a circle | Bruß, Cinchetti, D'Ariano, Macchiavello, *Phys. Rev. A* 62 (2000) 012302 |
| Limit on what is learned in one basis for a given error in the other | Fuchs, Gisin, Griffiths, Niu, Peres, *Phys. Rev. A* 56 (1997) 1163 |

## Reproduce

From this folder:

```sh
python -m venv .venv
.venv/bin/pip install -r requirements.txt      # Python 3.10 or later
.venv/bin/python reproduce.py
# On Windows: .venv\Scripts\pip install -r requirements.txt and .venv\Scripts\python reproduce.py
```

`reproduce.py` runs the three scripts, regenerates the figures in `figures/` and writes what each script prints to `results/`. Each script can also be run on its own. The logs of our own run are in [`results/`](results/). The random seed is fixed.

Everything was run on classical simulators. Nothing in this folder was run on quantum hardware.

## Layout

| Path | What it is |
|---|---|
| [`overview_check.py`](overview_check.py) | The numbers checked in this folder |
| [`overview_figures.py`](overview_figures.py) | The circuit figure of the article, and its checks |
| [`overview_curve.py`](overview_curve.py) | The figure with the curve g(x) and the two benchmarks, and its checks |
| [`reproduce.py`](reproduce.py) | Runs the three scripts and writes their logs |
| [`data/`](data/) | Optima of two semidefinite programs of later articles, compared here with a closed formula |
| [`figures/`](figures/) | The two figures of the article |
| [`results/`](results/) | Logs of our run of `reproduce.py` |

## How this work is done

This is a review and a reproducible lab built on published work, not a report of new results. AI assistance was used to write the numerical and circuit code (Python). RatioLabs takes responsibility for the content.

Statements about what a paper contains were checked against the paper itself; where we could only read an abstract or a bibliographic record, we do not cite the paper for a specific claim.

## License

Code in this folder is licensed under the Apache License, Version 2.0. See [LICENSE](../LICENSE).

Copyright 2026 [RatioLabs](https://www.ratiolabs.eu)
