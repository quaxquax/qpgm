# Related Work & Theoretical References

## 1. Landscape Summary
There is currently **no maintained, general-purpose Python library** that unifies Quantum Bayesian Networks (QB-Nets), Quantum Markov Chains (QMCs), and causal `do()`-calculus on top of `quimb` and `autoray`. Existing open-source work falls into three distinct categories:
1. Legacy symbolic/custom-contraction QB-Net tools (`quantum-fog`).
2. Theoretical tensor-network formulations of quantum causal networks (Choi–Jamiołkowski tensor networks).
3. Specialized sequence-modeling research scripts for Hidden Quantum Markov Models (HQMMs) and Born machines.

`qpgm` bridges these gaps by compiling causal quantum DAGs and 1D Kraus chains directly into `quimb.tensor.TensorNetwork` objects for exact (`cotengra`), approximate (`D1BP`/`D2BP`), and gradient-based (`autoray`) inference.

---

## 2. Foundational Formalisms & Legacy Implementations

### Quantum Bayesian Networks (QB-Nets)
* **Repository:** [artiste-qb-net/quantum-fog](https://github.com)
* **Author:** Robert R. Tucci
* **Relevance to `qpgm`:** Introduced the original Quantum Bayesian Network formalism (replacing classical Conditional Probability Tables with complex Conditional Amplitude Tables) and demonstrated canonical examples such as Quantum Monty Hall and quantum causal inference. `qpgm` modernizes this paradigm by replacing custom junction-tree/variable-elimination code with `quimb` hyper-index tensor contractions and `autoray` backend agnosticism.

### Choi–Jamiołkowski Tensor Networks for Hybrid Bayesian Networks
* **Repository:** [B1rby/choi-tensor-networks](https://github.com)
* **Relevance to `qpgm`:** Formalizes classical, quantum, and hybrid Bayesian networks under a unified tensor contraction framework via the Choi–Jamiołkowski isomorphism. This directly aligns with `qpgm`'s `QuimbCompiler.to_decohered_tn()` mode, where double-sided (`KET`/`BRA`) density tensors and shared Kraus indices execute superoperator channels without materializing full $\chi^2 \times \chi^2$ Choi matrices.

---

## 3. Quantum Markov Chains & Hidden Quantum Markov Models (HQMMs)

### Tensor Networks for Probabilistic Modeling & QHMMs
* **Repositories:**
  * [glivan/tensor_networks_for_probabilistic_modeling](https://github.com)
  * [majavid/Circular-Hidden-Quantum-Markov-Models](https://github.com)
* **Relevance to `qpgm`:** Reference implementations of Matrix Product State (MPS) and Kraus-operator Hidden Quantum Markov Models for discrete sequence modeling and likelihood evaluation. Useful as algorithmic benchmarks when extending `QuantumMarkovChain` with expectation-maximization (EM) or Riemannian/manifold optimization over Stiefel/isometric Kraus manifolds.

### Bayesian & Probabilistic Tensor Networks
* **Repository:** [ranshiju/BayesianTN](https://github.com)
* **Relevance to `qpgm`:** Demonstrates PyTorch-based training of normalized tree-structured tensor networks for probabilistic inference, providing patterns for maintaining tensor normalization constraints during gradient descent.

---

## 4. `quimb` & `autoray` Implementation Patterns

When implementing differentiable learning, custom backend wrappers, or loopy inference in `qpgm`, reference the following upstream `quimb` resources:

* **Parametrized Tensor Optimization (`PTensor`):**
  * **Reference:** [quimb Parametrized Tensor Network Training Example (`ex_tn_train_circuit.ipynb`)](https://github.com)
  * **Usage:** Demonstrates how to wrap unconstrained real/complex parameters into unitary or isometric `quimb` tensors (`quimb.tensor.PTensor`) and optimize loss functions (e.g., negative log-likelihood $-\log P(\text{evidence})$) via JAX, PyTorch, or SciPy L-BFGS.
* **Custom Backend & Contraction Orchestration:**
  * **Reference:** [quimb Discussion #283: Building Custom Wrappers over `quimb` and `cotengra`](https://github.com)
  * **Usage:** Best practices for keeping `quimb` tensor tags, hyper-indices, and `cotengra` path optimizers decoupled from domain-specific graph wrappers.
* **Loopy Belief Propagation (`D1BP` / `D2BP`):**
  * **Reference:** `quimb.tensor.belief_propagation` (specifically `D1BP` for single-sided amplitude networks and `D2BP` for double-sided density networks)
  * **Usage:** Provides message-passing approximations on cyclic `QuantumBayesNet` topologies where exact contraction treewidth is prohibitive.

---

## 5. Stochastic–Quantum Correspondence (Barandes)

* **Paper:** Jacob A. Barandes, *The Stochastic-Quantum Correspondence* ([arXiv:2302.10778](https://arxiv.org/abs/2302.10778), 2023), and related follow-ups on indivisible stochastic processes as a formulation of quantum dynamics.
* **Core idea:** Every unitary quantum dynamics on a Hilbert space induces a **unistochastic** transition matrix $\Gamma = |\Theta|^2$ on configurations, and conversely quantum theory can be formulated as an *indivisible* stochastic process: the one-step $\Gamma$'s are perfectly ordinary column-stochastic matrices, but they fail to compose — no non-negative stochastic intermediate $\Gamma_{2\leftarrow1}$ reproduces the coherent two-step $\Gamma_{2\leftarrow0}$. Indivisibility (negative entries in the formal intermediate factor) is the precise stochastic signature of interference.
* **Relevance to `qpgm`:** The library's node abstractions already carry exactly the data this correspondence needs: `AmplitudeNode` amplitudes give unistochastic $\Gamma = |A|^2$ directly, and `QuantumMarkovNode` Kraus operators give configuration-basis channels $\Gamma_{j,i} = \langle j|\mathcal{E}(|i\rangle\langle i|)|j\rangle$. `qpgm/inference/correspondence.py` (spec: `correspondence_api.md`) exposes these projections plus `check_indivisibility`, letting users diagnose where a model's dynamics leaves the divisible classical-stochastic landscape. The double-slit benchmark is the canonical example: $\Gamma_{H}\Gamma_{H}$ is flat while $|H^2|^2 = I$.
