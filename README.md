# qpgm — Quantum Probabilistic Graphical Models

A clean-slate Python library for modeling, simulating, and learning
**Quantum Bayesian Networks (QB-Nets)**, **Quantum Markov Chains (QMCs)**,
and **Quantum Hidden Markov Models (QHMMs)**, compiling high-level graphical
models into [`quimb`](https://quimb.readthedocs.io) tensor networks.

`qpgm` supersedes [quantum-fog](https://github.com/artiste-qb-net/quantum-fog):
same aspiration, but it replaces bespoke graph-contraction engines with
`quimb`/`cotengra` tensor-network execution and extends undirected
probabilistic graphical modeling further into the quantum realm
(Kraus/MPS–MPDO chains in addition to amplitude DAGs).

## Status

Early development — see `architecture.md` for the full specification and
implementation roadmap. Phase 1 (core data structures + validation) is in
place.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
```

## Test

```bash
pytest
```
