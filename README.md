# qpgm — Quantum Probabilistic Graphical Models

A clean-slate Python library for modeling, simulating, and learning
**Quantum Belief Networks (QB-Nets)**, **Quantum Markov Chains (QMCs)**,
and **Quantum Hidden Markov Models (QHMMs)**, compiling high-level graphical
models into [`quimb`](https://quimb.readthedocs.io) tensor networks.

`qpgm` builds on [quantum-fog](https://github.com/artiste-qb-net/quantum-fog):
similar aspiration, but it replaces bespoke graph-contraction engines with
`quimb`/`cotengra` tensor-network execution and extends undirected
probabilistic graphical modeling further into the quantum realm
(Kraus/MPS–MPDO chains in addition to amplitude DAGs). And it also makes a connection 
with the quantum stochastic correspondence formalism proposed by Jacob Barandes.

## Status

Early Beta release. Usage tutorial currently under development. You can run 
and edit the Marimo notebooks locally. WASM compiled versions are also available 
online as reference documentation ([1st chapter only at this time](https://quantumgl.org/qpgmdocs/01_core_nodes.html)).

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
