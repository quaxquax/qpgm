# Architecture Specification: `qpgm` (Quantum Probabilistic Graphical Models)

## 1. Overview & Goals
`qpgm` is a clean-slate Python library for modeling, simulating, and learning **Quantum Belief Networks (QB-Nets)**, **Quantum Markov Chains (QMCs)**, and **Quantum Hidden Markov Models (QHMMs)**. 

Instead of maintaining bespoke graph-contraction and variable-elimination engines (like legacy `quantum-fog`), `qpgm` separates **causal/probabilistic semantics** from **tensor network execution**, compiling high-level graphical models directly into `quimb.tensor.TensorNetwork` objects.

### Core Design Principles
1. **Backend Agnosticism (`autoray`):** All tensor operations support NumPy, JAX, PyTorch, and CuPy seamlessly, enabling end-to-end gradient-based learning of quantum amplitudes and Kraus operators.
2. **Dual-Mode Compilation (Coherent vs. Decohered):** Nodes store pure complex amplitudes or Kraus operators. At inference time, the compiler builds either a **single-sided amplitude TN** (for pure transition amplitudes) or a **double-sided ket/bra density TN** (for classical observations, marginalization, and open quantum noise).
3. **Hyper-Index Native:** Parent variables feeding multiple child nodes map directly to shared string indices in `quimb`—eliminating manual Kronecker delta (`COPY`) tensors.
4. **Unified DAG & Chain Engine:** Both `QuantumBeliefNet` (arbitrary DAGs) and `QuantumMarkovChain` (1D sequential/MPS/MPDO topologies) compile to standard `quimb` networks, sharing exact (`cotengra`) and approximate (`quimb.tensor.belief_propagation`) inference engines.
5. **Stochastic–Quantum Correspondence (Barandes):** Every node can be projected to a column-stochastic transition matrix $\Gamma$—$|\Theta|^2$ (unistochastic) from an `AmplitudeNode`, or the configuration-basis channel $\Gamma_{j,i} = \langle j|\mathcal{E}(|i\rangle\langle i|)|j\rangle$ from a `QuantumMarkovNode`—with indivisibility diagnostics ($\Gamma_{2\leftarrow0} \stackrel{?}{\approx} \Gamma_{2\leftarrow1}\Gamma_{1\leftarrow0}$) that locate exactly where coherent dynamics leaves the divisible classical-stochastic landscape of Barandes' stochastic-quantum correspondence.

---

## 2. Repository & Module Structure

```text
qpgm/
├── pyproject.toml               # Dependencies: quimb, autoray, cotengra, numpy, scipy
                                 # Dev/test extra: pytest
└── src/
    └── qpgm/
        ├── __init__.py
        ├── core/
        │   ├── __init__.py
        │   ├── variables.py     # QVar definitions (wire labels & Hilbert space dims)
        │   ├── nodes.py         # AmplitudeNode (QB-Net) & QuantumMarkovNode (QMC/QHMM)
        │   └── validation.py    # Isometric, unitary, and CPTP completeness checks
        ├── graphs/
        │   ├── __init__.py
        │   ├── base.py          # Abstract GraphicalModel container & do-calculus hooks
        │   ├── dag.py           # QuantumBeliefNet (DAG validation, causal interventions)
        │   └── chain.py         # QuantumMarkovChain & iQMC (MPS/MPDO sequential models)
        ├── inference/
        │   ├── __init__.py
        │   ├── compiler.py      # QuimbCompiler: compiles QPGM -> single/double-sided TN
        │   ├── correspondence.py # Barandes Gamma extraction & indivisibility diagnostics
        │   ├── exact.py         # Exact marginals, conditionals, log-likelihood via cotengra
        │   ├── approximate.py   # Wrapper for quimb D1BP / D2BP belief propagation & MPS sweeps
        │   └── learning.py      # JAX gradient learning w/ constraint-preserving parameterizations
        └── viz/
            ├── __init__.py
            └── plotting.py      # Causal DAG rendering & quimb tensor network layout
```

---

## 3. Core Data Structures & Interfaces

### 3.1 Variables (`qpgm/core/variables.py`)
Every random variable or quantum register is an immutable `QVar` representing a wire label and discrete Hilbert space dimension $d$.

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class QVar:
    name: str
    dim: int

    def __post_init__(self):
        if self.dim < 1:
            raise ValueError(f"QVar '{self.name}' dimension must be >= 1, got {self.dim}")
```

### 3.2 Nodes (`qpgm/core/nodes.py`)

#### A. `AmplitudeNode` (For `QuantumBeliefNet`)
Represents a complex Conditional Amplitude Table $A(X \mid \text{Pa}(X))$ generalizing classical CPTs (Robert Tucci’s formalism).
* **Tensor Index Order:** `(child, parent_1, parent_2, ...)`
* **Invariant (Isometry):** For every parent configuration $\text{pa}(x)$, $\sum_x |A(x \mid \text{pa}(x))|^2 = 1$.
* **Impossible parent configs:** legacy quantum-fog networks (e.g. `YoungDoubleSlit.bif`) use *zero rows* for parent configurations that can never occur. Strict validation rejects these; pass `allow_impossible_parents=True` to permit zero-norm rows (a `UserWarning` is emitted; partially-subnormalized rows are still rejected).

```python
import warnings
from autoray import numpy as anp          # lazy numpy-namespace dispatcher (backend agnostic)
from numpy.typing import ArrayLike

class AmplitudeNode:
    def __init__(
        self,
        name: str,
        child: QVar,
        parents: list[QVar],
        amplitudes: ArrayLike,
        validate: bool = True,
        allow_impossible_parents: bool = False,
    ):
        self.name = name
        self.child = child
        self.parents = parents
        self.all_vars = [child] + list(parents)
        self.data = amplitudes
        self.allow_impossible_parents = allow_impossible_parents

        expected_shape = tuple(v.dim for v in self.all_vars)
        if self.data.shape != expected_shape:
            raise ValueError(f"Expected shape {expected_shape}, got {self.data.shape}")

        if validate:
            self.validate_isometry()

    @classmethod
    def from_probabilities(cls, name, child, parents, cpt: ArrayLike, **kw):
        """Builds a classical node: real non-negative amplitudes A = sqrt(P)."""
        return cls(name, child, parents, amplitudes=anp.sqrt(cpt), **kw)

    def validate_isometry(self, atol: float = 1e-6):
        """Verifies sum_{child} |A(child | parents)|^2 == 1 for all parent configs."""
        probs = anp.abs(self.data) ** 2
        norm = anp.sum(probs, axis=0)   # one norm per parent configuration
        if self.allow_impossible_parents:
            zero = anp.abs(norm) <= atol
            if anp.any(zero):
                warnings.warn(
                    f"Node '{self.name}' has zero-norm parent configs "
                    "(treated as unreachable)", UserWarning)
            bad = (anp.abs(norm - 1.0) > atol) & ~zero
            if anp.any(bad):
                raise ValueError(f"Node '{self.name}' failed normalization")
        else:
            diff = anp.max(anp.abs(norm - 1.0))
            if float(diff) > atol:
                raise ValueError(f"Node '{self.name}' failed normalization (max err: {diff:.2e})")
```

#### B. `QuantumMarkovNode` (For `QuantumMarkovChain` / `QHMM`)
Represents a single discrete time step $t$ with a latent quantum memory register $M_t$, a Kraus environment channel $K_t$, and an optional visible classical/quantum emission $Y_t$.
* **Tensor Index Order:** `(emission_y, kraus_k, mem_in, mem_out)` with shape $(d, r, \chi_{\text{in}}, \chi_{\text{out}})$.
  * $r = 1$: Pure coherent evolution (MPS site tensor).
  * $r > 1$: Noisy / open quantum evolution (MPDO / Kraus channel).
  * $d = 1$: Unobserved latent step.
* **⚠ Layout caution:** with the `(in, out)` axis order, `data[y, k, i, j]` $= \langle j | K_{y,k} | i \rangle$ — i.e. `data[y, k]` stores the **transpose** of the Kraus matrix that acts as $|out\rangle = K|in\rangle$ in standard `(row, col)` numpy convention. When building a node from ordinary matrices, store `K[y, k] = M.T` (irrelevant for symmetric matrices like $H$, $X$, $I$, but critical for e.g. $P_y E$ instrument elements).
* **Invariant (CPTP Completeness):** $\sum_{y=0}^{d-1} \sum_{k=0}^{r-1} K_{y,k}^\dagger K_{y,k} = I_{\chi_{\text{in}}}$.

```python
from autoray import numpy as anp
import quimb.tensor as qtn
from numpy.typing import ArrayLike

class QuantumMarkovNode:
    def __init__(
        self,
        name: str,
        mem_in: QVar,
        mem_out: QVar,
        emission: QVar | None = None,
        kraus_ops: ArrayLike = None,
        validate: bool = True,
    ):
        self.name = name
        self.mem_in = mem_in
        self.mem_out = mem_out
        self.emission = emission or QVar(f"{name}_null_emit", dim=1)
        self.data = self._canonicalize_shape(kraus_ops)
        self.kraus_var = QVar(f"{name}_kraus", dim=self.data.shape[1])

        if validate:
            self.validate_cptp()

    def _canonicalize_shape(self, arr):
        if len(arr.shape) == 3:
            return anp.reshape(arr, (arr.shape[0], 1, arr.shape[1], arr.shape[2]))
        if len(arr.shape) == 4:
            return arr
        raise ValueError(f"Expected 3D (d, chi_in, chi_out) or 4D (d, r, chi_in, chi_out), got {arr.shape}")

    def validate_cptp(self, atol: float = 1e-6):
        """Verifies sum_{y, k} K_{y,k}^dagger K_{y,k} == I_{chi_in}."""
        gram = anp.einsum("ykab,ykcb->ac", anp.conj(self.data), self.data)
        eye = anp.eye(self.mem_in.dim, dtype=gram.dtype, like=gram)
        diff = anp.max(ar.abs(gram - eye))
        if float(diff) > atol:
            raise ValueError(f"Node '{self.name}' violates CPTP completeness (max err: {diff:.2e})")

    def to_quimb_tensors(self, observed_y: int | None = None) -> list[qtn.Tensor]:
        """Compiles into double-sided ket/bra tensors with automatic Kraus environment tracing."""
        ket_inds = [self.emission.name, self.kraus_var.name, f"{self.mem_in.name}_ket", f"{self.mem_out.name}_ket"]
        bra_inds = [f"{self.emission.name}_bra", self.kraus_var.name, f"{self.mem_in.name}_bra", f"{self.mem_out.name}_bra"]

        t_ket = qtn.Tensor(data=self.data, inds=ket_inds, tags={self.name, "KET"})
        t_bra = qtn.Tensor(data=anp.conj(self.data), inds=bra_inds, tags={self.name, "BRA"})
        tensors = [t_ket, t_bra]

        if observed_y is not None:
            proj = self._basis_vector(self.emission.dim, observed_y)
            tensors.append(qtn.Tensor(data=proj, inds=[self.emission.name], tags={self.name, "OBS"}))
            tensors.append(qtn.Tensor(data=proj, inds=[f"{self.emission.name}_bra"], tags={self.name, "OBS"}))
        else:
            # Trace out unobserved emission
            t_bra.reindex_({f"{self.emission.name}_bra": self.emission.name})

        return tensors

    def _basis_vector(self, dim: int, idx: int):
        import numpy as np
        vec = np.zeros(dim, dtype=self.data.dtype)
        vec[idx] = 1.0
        return anp.asarray(vec, like=self.data)
```

---

## 4. Graph Containers (`qpgm/graphs/`)

### 4.1 `QuantumBeliefNet` (`dag.py`)
* Stores a directed acyclic graph of `AmplitudeNode`s.
* **Cycle Detection:** Validates DAG acyclicity whenever a node is added.
* **Causal Interventions (`do(interventions: dict[str, Array])`):** Returns a new `QuantumBeliefNet` where each intervened variable $X$ has its incoming parent edges severed and its node replaced by a root `AmplitudeNode(child=X, parents=[], amplitudes=state_vec)`.

### 4.2 `QuantumMarkovChain` (`chain.py`)
* Stores an initial density/state node $\rho_0$ on $M_0$ followed by an ordered sequence of `QuantumMarkovNode` steps $t = 0, \dots, T-1$.
* **Time-Homogeneous / Infinite Chains (`iQMC`):** Supports repeating a single transition kernel $K$ and computing stationary states $\rho_\infty$ and spectral gaps $\Delta = 1 - |\lambda_2|$ by wrapping a single ket/bra transfer step as a `scipy.sparse.linalg.LinearOperator`.
* *Naming note:* "Quantum Markov Chain" here means a sequential Kraus/MPS–MPDO model (quantum channel with memory register), **not** quantum Monte Carlo.

---

## 5. The `quimb` Compiler (`qpgm/inference/compiler.py`)

`QuimbCompiler` translates any `GraphicalModel` into a `qtn.TensorNetwork` on demand:

1. **Coherent Compilation (`to_coherent_tn`):**
   * Maps each `AmplitudeNode` to a single `qtn.Tensor` with `inds=[v.name for v in node.all_vars]`.
   * Attaches conjugated state vectors \(\langle e \vert{}\) to observed variables.
   * Contraction yields a complex probability amplitude \(\psi \in \mathbb{C}\).

2. **Decohered / Mixed Compilation (`to_decohered_tn`):**
   * Clones every node into a `KET` tensor (`{var}_ket`) and a `BRA` tensor (`{var}_bra` with conjugated data).
   * **Variable Wire Routing:**
     * `var in query_vars`: Both `{var}_ket` and `{var}_bra` remain open, yielding the unnormalized reduced density matrix \(\tilde{\rho}_{\text{query}}\).
     * `var in evidence`: Attaches measurement projector \(\vert{}e\rangle\langle e\vert{}\) to `{var}_ket` and `{var}_bra`. (v1 supports projective basis evidence only; general POVM elements \(E_e\) are a planned extension, not part of the v1 interface.)
     * `var in coherent_vars`: Leaves `{var}_ket` and `{var}_bra` separate internally until downstream measurement (preserving quantum interference across intermediate hidden nodes).
     * **All other latent variables (default):** Fuses `{var}_bra` into `{var}_ket` (`tn.reindex_({f"{var}_bra": f"{var}_ket"})`), performing an exact partial trace \(\text{Tr}_{\text{latent}}(\cdot)\).

---

## 6. Inference & Learning Engine (`qpgm/inference/`)

### 6.1 Exact Inference (`exact.py`)
* **Posterior Density Matrix & Probabilities:**

```python
def query_posterior(model, query_vars: list[str], evidence: dict[str, Array],
                    coherent_vars: list[str] | None = None, optimize="auto-hq"):
    tn = QuimbCompiler.to_decohered_tn(model, query_vars=query_vars, evidence=evidence,
                                       coherent_vars=coherent_vars)
    # quimb requires explicit output_inds for hyper-index networks (any index
    # shared by >2 tensors); the result is a Tensor, use to_dense.
    out_inds = [f"{v}_ket" for v in query_vars] + [f"{v}_bra" for v in query_vars]
    rho_unnorm = tn.contract(output_inds=out_inds, optimize=optimize)
    rho_unnorm = rho_unnorm.to_dense([f"{v}_ket" for v in query_vars],
                                     [f"{v}_bra" for v in query_vars])
    # Trace over query ket/bra pairs to get scalar evidence P(evidence)
    prob_evidence = compute_trace(rho_unnorm, query_vars)
    return rho_unnorm / prob_evidence, prob_evidence
```

* **Sequential MPS/MPDO Contraction (for `QuantumMarkovChain`):** Contracts left-to-right ($t=0 \to T$) maintaining a boundary tensor of shape $(\chi_t, \chi_t)$, guaranteeing $O(T \cdot d \cdot r \cdot \chi^3)$ time and $O(\chi^2)$ memory scaling.

### 6.2 Approximate Inference (`approximate.py`)
* Wraps `quimb.tensor.belief_propagation.D1BP` / `D2BP` to support loopy `QuantumBeliefNet` topologies where exact contraction treewidth is prohibitive. Public API: `estimate_evidence_bp` (scalar P(evidence)), `query_marginal_bp` (normalized marginal via one projector-clamped BP run per query value), `estimate_amplitude_bp` (coherent single-sided amplitude).
* ⚠ **quimb BP requires pairwise index networks.** Both BP classes assume every index touches exactly 2 tensors, but the compiled decohered networks have hyper indices (fused latent ket/bra wires, or any variable with ≥2 children). Always pass compiled networks through `tn.hyperinds_resolve()` first; it inserts COPY tensors that split hyper indices into pairwise bonds (the wrapper does this automatically).
* ⚠ **`D2BP` contracts the network against its conjugate dual** (Frobenius norm squared), so `contract()` returns |scalar|² — `D1BP` is the default; the `D2BP` path square-roots the result.
* ⚠ **Deterministic zeros** (e.g. excluded Monty-Hall door configs) produce exact-zero BP messages; quimb's default `L2phased` normalizer turns those into 0/0 NaNs. The wrapper injects a zero-safe message normalizer, and `query_marginal_bp` maps non-finite clamped joints to 0 (a genuinely zero-mass branch).
* On trees BP is exact (verified against `exact.query_posterior` on Monty Hall); on loopy graphs marginals typically remain far more accurate than the evidence scalar.

### 6.2B Differentiable Learning (`learning.py`)
* JAX-based gradient descent on $-\log P(\text{evidence})$ with constraint-preserving parameterizations (jax is an optional dependency: `pip install qpgm[learning]`). `fit_amplitudes(model, evidence, ...)` holds raw unconstrained parameters and re-projects through `constrain_amplitudes` (per-parent-config column normalization) at every step, so every iterate is a valid model. `constrain_kraus_ops` enforces CPTP completeness via the polar normalization $M \to M (M^\dagger M)^{-1/2}$ on the stacked Kraus matrix (equivalent to Choi $J=LL^\dagger$ normalized to $\text{Tr}_{\text{out}} J = I$), and is a fixed point on the manifold. Gradients flow through the `QuimbCompiler` decohered contraction unchanged (autoray dispatches to `jax.numpy`; enable `jax_enable_x64` to stay in complex128).

### 6.3 Stochastic–Quantum Correspondence (`correspondence.py`)
Exposes Barandes-style unistochastic transition matrices ($\Gamma$) and indivisibility diagnostics from the core node abstractions, connecting `qpgm` to the stochastic-quantum correspondence (Barandes 2023): quantum dynamics can be recast as *indivisible* stochastic processes on an enlarged configuration space, and the failure of a putative intermediate stochastic factor to stay non-negative is exactly the signature of coherence/interference.

* **Column-stochastic convention:** $\Gamma[\text{out}, \text{in}]$, so $p_{\text{out}} = \Gamma\, p_{\text{in}}$ (aligned with `forward_sweep`'s `mem_in -> mem_out` direction).
* **`amplitude_to_gamma(node, parent_evidence=None, flatten_parents=True)`:** $\Gamma = |A|^2$; slices conditioned parents or flattens the remaining parent axes into one column index.
* **`markov_to_gamma(node, emission=None)`:** configuration-basis channel $\Gamma_{j,i} = \sum_{y,k} |K_{y,k,i,j}|^2$ (column-stochastic by CPTP completeness), optionally emission-resolved into unnormalized instrument matrices $\Gamma^{(y)}$.
* **`compose_gammas` / `check_indivisibility`:** incoherent composition of time-ordered $\Gamma$'s, and a least-squares test of whether $\Gamma_{2\leftarrow0}$ factors through a valid (non-negative, column-stochastic) intermediate $\Gamma_{2\leftarrow1}$. Negative intermediate entries or a nonzero residual flag genuinely indivisible (coherent) dynamics.

The full API contract is specified in `correspondence_api.md`.

---

## 7. Implementation Roadmap for Coding Agent
1. **Phase 1: Core & Validation (`core/`)**
   * Implement `QVar`, `AmplitudeNode` (including `from_probabilities` for classical CPTs and the `allow_impossible_parents` escape hatch for legacy zero-row networks), and `QuantumMarkovNode` using `autoray` for all array ops (`einsum`, `conj`, `reshape`, `abs`).
   * Add unit tests verifying isometry and CPTP validation errors on invalid tensors, and the `allow_impossible_parents` warning behavior on zero-norm rows.
2. **Phase 2: Stochastic–Quantum Correspondence (`inference/correspondence.py`)**
   * Implement the Barandes correspondence layer per `correspondence_api.md`: `amplitude_to_gamma`, `markov_to_gamma`, `compose_gammas`, `check_indivisibility`, `validate_column_stochastic`, and the `IndivisibilityReport` dataclass. Depends only on Phase 1 core — no compiler required.
   * Add unit tests: column-stochasticity of both node types' $\Gamma$'s, and an indivisibility test showing the coherent two-step Hadamard square $|H^2|^2 = I$ cannot be reproduced by composing the incoherent step matrices $\Gamma_H = |H|^2$.
3. **Phase 3: Graph Models & Compiler (`graphs/`, `inference/compiler.py`)**
   * Implement `QuantumBeliefNet` with cycle checking and `do()` causal interventions.
   * Implement `QuimbCompiler` supporting both `to_coherent_tn` and `to_decohered_tn`.
4. **Phase 4: Exact & Sequential Inference (`inference/exact.py`)**
   * Implement `cotengra`-backed contraction for DAGs and $O(T\chi^3)$ left-to-right boundary sweep for `QuantumMarkovChain`.
   * Verify correctness with two benchmark integration tests:
     1. **Classical Monty Hall & Quantum Young Double Slit:** both live on the same three-node V-shaped (collider) motif. Classical Monty Hall (decohered): verify the posterior $(1/3, 0, 2/3)$. Quantum double slit (the canonical `YoungDoubleSlit.bif` network from quantum-fog): verify exact destructive interference $P(\text{spot}) = 0$ when the path variables are kept coherent, versus $P(\text{spot}) = 0.01$ under which-path evidence or default latent decoherence.
     2. **Noisy Quantum Hidden Markov Model:** Verify trajectory likelihood $\sum_{y_{0:T}} P(y_{0:T}) = 1$ across arbitrary Kraus rank $r > 1$.
5. **Phase 5: Differentiable Learning & Approximate BP (`inference/approximate.py`)**
   * Add a JAX/PyTorch gradient test optimizing node parameters via log-likelihood $-\log P(\text{evidence})$.
   * Integrate `quimb.tensor.belief_propagation` for loopy graphs.
   * **Constraint-preserving parameterization:** gradient updates must respect the node invariants, so do not optimize the raw amplitude/Kraus tensors directly. Parameterize each node with an unconstrained tensor mapped onto the constraint manifold:
     * `AmplitudeNode`: unconstrained complex tensor, normalized per parent configuration (per-column) to yield isometric amplitudes.
     * `QuantumMarkovNode`: unconstrained tensors mapped to a CPTP Kraus set via Choi normalization (e.g. parameterize the Choi matrix as $J = L L^\dagger$, then normalize so $\text{Tr}_{\text{out}}(J) = I$).

## 8. Graph Container Reference Implementations (`qpgm/graphs/`)

### 8.1 `QuantumBeliefNet` (`qpgm/graphs/dag.py`)
Manages directed acyclic causal graphs of `AmplitudeNode` objects, handles topological cycle validation, and supports Pearl-style causal interventions (`do()`).

```python
from collections import deque
from numpy.typing import ArrayLike
from qpgm.core.variables import QVar
from qpgm.core.nodes import AmplitudeNode


class QuantumBeliefNet:
    """
    Directed Acyclic Graph (DAG) of quantum conditional amplitude tables.
    """

    def __init__(self, nodes: list[AmplitudeNode] | None = None):
        self._nodes: dict[str, AmplitudeNode] = {}
        self._vars: dict[str, QVar] = {}
        self._parents: dict[str, list[str]] = {}
        self._children: dict[str, list[str]] = {}

        if nodes:
            for node in nodes:
                self.add_node(node)

    @property
    def nodes(self) -> list[AmplitudeNode]:
        return list(self._nodes.values())

    @property
    def variables(self) -> list[QVar]:
        return list(self._vars.values())

    def get_node(self, var_name: str) -> AmplitudeNode:
        return self._nodes[var_name]

    def add_node(self, node: AmplitudeNode) -> None:
        child_name = node.child.name
        if child_name in self._nodes:
            raise ValueError(f"Variable '{child_name}' already has a defining node.")

        # Register variables and check dimension consistency
        for v in node.all_vars:
            if v.name in self._vars and self._vars[v.name].dim != v.dim:
                raise ValueError(
                    f"Dimension mismatch for '{v.name}': "
                    f"existing {self._vars[v.name].dim} vs new {v.dim}"
                )
            self._vars[v.name] = v

        parent_names = [p.name for p in node.parents]

        # Tentatively wire edges and verify DAG acyclicity
        self._nodes[child_name] = node
        self._parents[child_name] = parent_names
        self._children.setdefault(child_name, [])
        for p_name in parent_names:
            self._children.setdefault(p_name, []).append(child_name)

        if self._has_cycle():
            # Rollback on cycle detection
            del self._nodes[child_name]
            del self._parents[child_name]
            for p_name in parent_names:
                self._children[p_name].remove(child_name)
            raise ValueError(f"Adding node '{child_name}' creates a directed cycle.")

    def _has_cycle(self) -> bool:
        """Kahn's algorithm for cycle detection."""
        in_degree = {v: len(self._parents.get(v, [])) for v in self._vars}
        queue = deque([v for v, deg in in_degree.items() if deg == 0])
        visited = 0

        while queue:
            curr = queue.popleft()
            visited += 1
            for nxt in self._children.get(curr, []):
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    queue.append(nxt)

        return visited != len(self._vars)

    def do(self, interventions: dict[str, ArrayLike]) -> "QuantumBeliefNet":
        """
        Causal intervention do(X = |psi>):
        Returns a new QuantumBeliefNet with incoming edges to intervened variables
        severed and their nodes replaced by fixed root state vectors.
        """
        new_nodes = []
        for var_name, node in self._nodes.items():
            if var_name in interventions:
                state_vec = interventions[var_name]
                root_node = AmplitudeNode(
                    name=f"do_{var_name}",
                    child=node.child,
                    parents=[],
                    amplitudes=state_vec,
                    validate=True,
                )
                new_nodes.append(root_node)
            else:
                new_nodes.append(node)

        return QuantumBeliefNet(nodes=new_nodes)
```

---

### 8.2 `QuantumMarkovChain` (`qpgm/graphs/chain.py`)
Manages sequential 1D quantum chains (MPS/MPDO topologies), providing \(O(T \chi^3)\) left-to-right boundary contraction and stationary-state / spectral-gap analysis for time-homogeneous chains.

```python
import numpy as np
from autoray import numpy as anp
import quimb.tensor as qtn
from numpy.typing import ArrayLike
from scipy.sparse.linalg import LinearOperator, eigs

from qpgm.core.variables import QVar
from qpgm.core.nodes import QuantumMarkovNode


class QuantumMarkovChain:
    """
    Sequential Quantum Markov Chain / Quantum Hidden Markov Model (QHMM).
    Evolves an initial latent density matrix rho_0 through a sequence of
    QuantumMarkovNode steps.
    """

    def __init__(
        self,
        init_var: QVar,
        init_rho: ArrayLike,
        steps: list[QuantumMarkovNode] | None = None,
        validate: bool = True,
    ):
        self.init_var = init_var
        self.init_rho = init_rho
        self.steps: list[QuantumMarkovNode] = []

        if validate:
            self._validate_init_rho()

        if steps:
            for step in steps:
                self.add_step(step)

    def _validate_init_rho(self, atol: float = 1e-6) -> None:
        expected = (self.init_var.dim, self.init_var.dim)
        if self.init_rho.shape != expected:
            raise ValueError(f"Expected init_rho shape {expected}, got {self.init_rho.shape}")
        trace = anp.trace(self.init_rho)
        if abs(float(anp.real(trace)) - 1.0) > atol:
            raise ValueError(f"Initial density matrix must have trace 1, got {trace}")

    def add_step(self, step: QuantumMarkovNode) -> None:
        expected_in = self.steps[-1].mem_out if self.steps else self.init_var
        if step.mem_in != expected_in:
            raise ValueError(
                f"Step '{step.name}' expects incoming memory '{step.mem_in.name}' "
                f"(dim={step.mem_in.dim}), but previous register is '{expected_in.name}' "
                f"(dim={expected_in.dim})."
            )
        self.steps.append(step)

    def to_quimb_tn(self, observations: dict[int, int] | None = None) -> qtn.TensorNetwork:
        """
        Compiles the full chain into a double-sided quimb TensorNetwork.
        `observations` maps step index t -> observed classical emission symbol y_t.
        """
        observations = observations or {}
        tensors = [
            qtn.Tensor(
                data=self.init_rho,
                inds=[f"{self.init_var.name}_ket", f"{self.init_var.name}_bra"],
                tags={"INIT_RHO"},
            )
        ]

        for t, step in enumerate(self.steps):
            obs_y = observations.get(t, None)
            tensors.extend(step.to_quimb_tensors(observed_y=obs_y))

        return qtn.TensorNetwork(tensors)

    def forward_sweep(
        self, observations: dict[int, int] | None = None
    ) -> tuple[ArrayLike, float]:
        """
        Exact O(T * d * r * chi^3) left-to-right boundary contraction.
        Returns:
            (rho_final_normalized, likelihood_of_observations)
        """
        observations = observations or {}
        rho = self.init_rho  # shape: (chi_0_ket, chi_0_bra)

        for t, step in enumerate(self.steps):
            K = step.data  # shape: (d, r, chi_in, chi_out)
            obs_y = observations.get(t, None)

            if obs_y is not None:
                # Slice emission index y = obs_y -> shape: (r, chi_in, chi_out)
                K_y = K[obs_y]
                # Contract: rho_{a, b} * K_{k, a, c} * conj(K)_{k, b, d} -> rho'_{c, d}
                rho = anp.einsum("ab,kac,kbd->cd", rho, K_y, anp.conj(K_y))
            else:
                # Marginalize over all emissions y and Kraus operators k
                rho = anp.einsum("ab,ykac,ykbd->cd", rho, K, anp.conj(K))

        prob_obs = float(anp.real(anp.trace(rho)))
        rho_norm = rho / prob_obs if prob_obs > 0 else rho
        return rho_norm, prob_obs

    @staticmethod
    def stationary_analysis(
        kernel_node: QuantumMarkovNode, num_eigenvalues: int = 2
    ) -> tuple[np.ndarray, float]:
        """
        For a time-homogeneous channel (mem_in.dim == mem_out.dim == chi),
        computes the steady-state density matrix rho_inf and spectral gap
        Delta = 1 - |lambda_2| using a matrix-free transfer operator.
        """
        chi = kernel_node.mem_in.dim
        if kernel_node.mem_out.dim != chi:
            raise ValueError("Stationary analysis requires mem_in.dim == mem_out.dim.")

        K = np.asarray(kernel_node.data)  # (d, r, chi, chi)

        def transfer_matvec(vec: np.ndarray) -> np.ndarray:
            rho = vec.reshape((chi, chi))
            rho_next = np.einsum("ab,ykac,ykbd->cd", rho, K, np.conj(K))
            return rho_next.reshape(-1)

        dim_op = chi * chi
        if num_eigenvalues + 2 >= dim_op:
            # Dense fallback: scipy eigs requires k < N - 1, which tiny
            # channels violate; below this size dense is faster anyway.
            mat = np.zeros((dim_op, dim_op), dtype=K.dtype)
            for j in range(dim_op):
                col = np.zeros(dim_op, dtype=K.dtype)
                col[j] = 1.0
                mat[:, j] = transfer_matvec(col)
            evals, evecs = np.linalg.eig(mat)
        else:
            op = LinearOperator(shape=(dim_op, dim_op), matvec=transfer_matvec, dtype=K.dtype)
            evals, evecs = eigs(op, k=num_eigenvalues, which="LM")

        # Sort eigenvalues by descending magnitude
        order = np.argsort(-np.abs(evals))
        evals = evals[order]
        evecs = evecs[:, order]

        rho_inf = evecs[:, 0].reshape((chi, chi))
        rho_inf = rho_inf / np.trace(rho_inf)
        spectral_gap = float(1.0 - np.abs(evals[1])) if len(evals) > 1 else 1.0

        return rho_inf, spectral_gap
```

## 9. Acceptance Test Suite (`tests/test_acceptance.py`)

This test suite acts as an executable specification for the coding agent. Passing all tests confirms:
1. **Validation invariants** (isometry & CPTP completeness) catch invalid quantum parameters, and the `allow_impossible_parents` flag admits legacy zero-row networks with a warning.
2. **Decohered `QuantumBeliefNet` inference** reproduces exact classical posteriors (Classical Monty Hall: 1/3 stay vs. 2/3 switch).
3. **Coherent `QuantumBeliefNet` inference** captures complex amplitude interference on the same collider motif (quantum Young double slit, after quantum-fog's canonical `YoungDoubleSlit.bif`: exact \(P(\text{spot}) = 0\) with coherent paths, \(P(\text{spot}) = 0.01\) under which-path evidence or latent decoherence).
4. **Causal `do()` interventions** sever incoming parent dependencies accurately.
5. **Noisy `QuantumMarkovChain` inference** preserves probability conservation (\(\sum_{y_{0:T}} P(y_{0:T}) = 1\)) across arbitrary Kraus ranks r > 1, matches full `quimb` TN contraction against the \(O(T\chi^3)\) forward sweep, and extracts valid stationary states \(\rho_\infty\).
6. **Correspondence layer** yields column-stochastic \(\Gamma\) matrices from both node types and correctly flags coherent two-step dynamics as indivisible (Barandes stochastic–quantum correspondence).

```python
import itertools
import numpy as np
import pytest

from qpgm.core.variables import QVar
from qpgm.core.nodes import AmplitudeNode, QuantumMarkovNode
from qpgm.graphs.dag import QuantumBeliefNet
from qpgm.graphs.chain import QuantumMarkovChain
from qpgm.inference.compiler import QuimbCompiler
from qpgm.inference.correspondence import (
    amplitude_to_gamma, markov_to_gamma, compose_gammas,
    check_indivisibility, validate_column_stochastic,
)


# =====================================================================
# 1. Core Validation Tests
# =====================================================================

def test_amplitude_node_rejects_unnormalized_columns():
    x = QVar("X", dim=2)
    # Sum of squared magnitudes = 0.5^2 + 0.5^2 = 0.5 != 1.0
    bad_amps = np.array([0.5, 0.5], dtype=np.complex128)
    with pytest.raises(ValueError, match="failed normalization"):
        AmplitudeNode(name="bad_x", child=x, parents=[], amplitudes=bad_amps)


def test_markov_node_rejects_non_cptp_channel():
    m0 = QVar("M0", dim=2)
    m1 = QVar("M1", dim=2)
    y0 = QVar("Y0", dim=2)
    # Zero tensor violates sum_{y,k} K^dag K = I
    bad_kraus = np.zeros((2, 1, 2, 2), dtype=np.complex128)
    with pytest.raises(ValueError, match="violates CPTP completeness"):
        QuantumMarkovNode(name="bad_step", mem_in=m0, mem_out=m1, emission=y0, kraus_ops=bad_kraus)


# =====================================================================
# 2. Classical Monty Hall Integration Tests
# =====================================================================

def _build_monty_hall_qbn() -> QuantumBeliefNet:
    """
    Constructs the classical 3-door Monty Hall network:
      - Prize P (dim=3): Uniform prior
      - Choice C (dim=3): Deterministic pick of door 0
      - Monty M (dim=3): Rule opening a goat door M != P and M != C
    Built from classical probability tables via AmplitudeNode.from_probabilities
    (A = sqrt(P)); inference is decohered, so it reproduces the classical posterior.
    """
    P = QVar("P", dim=3)
    C = QVar("C", dim=3)
    M = QVar("M", dim=3)

    # Uniform prior on Prize P
    prob_P = np.full(3, 1.0 / 3.0)
    node_P = AmplitudeNode.from_probabilities("Prize", child=P, parents=[], cpt=prob_P)

    # Deterministic player choice of door 0
    prob_C = np.array([1.0, 0.0, 0.0])
    node_C = AmplitudeNode.from_probabilities("Choice", child=C, parents=[], cpt=prob_C)

    # Monty's conditional probability table P(M | P, C), shape (3, 3, 3).
    # P(M|P,C)=0 whenever M=P or M=C; the host distributes uniformly over the
    # remaining doors (every parent config has at least one valid door, so
    # strict validation accepts this table as-is).
    prob_M = np.zeros((3, 3, 3))
    for p in range(3):
        for c in range(3):
            valid_doors = [m for m in range(3) if m != p and m != c]
            for m in valid_doors:
                prob_M[m, p, c] = 1.0 / len(valid_doors)

    node_M = AmplitudeNode.from_probabilities(
        "Monty", child=M, parents=[P, C], cpt=prob_M,
    )
    return QuantumBeliefNet([node_P, node_C, node_M])


def test_classical_monty_hall_decohered_posterior():
    """
    When Choice is classical (Door 0) and Monty opens Door 2,
    posterior probability of Prize must be:
      - Door 0 (Stay): 1/3
      - Door 1 (Switch): 2/3
      - Door 2 (Opened): 0
    """
    qbn = _build_monty_hall_qbn()

    # Observe Monty opened Door 2: |2>
    obs_M2 = np.array([0.0, 0.0, 1.0], dtype=np.complex128)
    tn = QuimbCompiler.to_decohered_tn(
        qbn, query_vars=["P"], evidence={"M": obs_M2}
    )
    rho_P_unnorm = tn.contract(output_inds=["P_ket", "P_bra"],
                               optimize="auto-hq").to_dense(["P_ket"], ["P_bra"])
    prob_M2 = np.real(np.trace(rho_P_unnorm))
    rho_P = rho_P_unnorm / prob_M2

    # Diagonal of reduced density matrix gives classical posterior probabilities
    post_probs = np.real(np.diag(rho_P))
    np.testing.assert_allclose(prob_M2, 0.5, atol=1e-6)
    np.testing.assert_allclose(post_probs, [1.0 / 3.0, 2.0 / 3.0, 0.0], atol=1e-6)


# =====================================================================
# 3. Quantum Young Double Slit Integration Tests
# =====================================================================
# Faithful port of quantum-fog's canonical YoungDoubleSlit.bif. The collider
# motif Root -> NL, Root -> NR, {NL, NR} -> Screen is structurally the same
# V-shaped B-Net as Monty Hall, but with complex amplitudes it encodes
# two-slit interference: the two indistinguishable paths cancel the spot.

def _build_young_double_slit_qbn() -> QuantumBeliefNet:
    """
    Quantum double slit as a QB-Net:
      - Root (dim=2): photon enters a balanced superposition of the two slits
      - NL = NOT Root, NR = Root: deterministic which-path wires
      - Screen | NL, NR: spot amplitude is -0.1 for the NL path and +0.1 for
        the NR path, so coherent superposition cancels the spot exactly.
    The (NL=0, NR=0) parent configuration is unreachable (zero row) — hence
    allow_impossible_parents=True on the Screen node.
    """
    root = QVar("Root", dim=2)
    nl = QVar("NL", dim=2)
    nr = QVar("NR", dim=2)
    screen = QVar("Screen", dim=2)

    s = 1.0 / np.sqrt(2.0)
    node_root = AmplitudeNode("Root", child=root, parents=[],
                              amplitudes=np.array([s, s], dtype=np.complex128))
    node_nl = AmplitudeNode("NL", child=nl, parents=[root],
            amplitudes=np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128))  # NL = NOT Root
    node_nr = AmplitudeNode("NR", child=nr, parents=[root],
            amplitudes=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128))  # NR = Root

    # A(Screen | NL, NR), index order (child, NL, NR); values from YoungDoubleSlit.bif
    amp_screen = np.zeros((2, 2, 2), dtype=np.complex128)
    amp_screen[0, 1, 0] = -0.1                                  # spot, path NL=1, NR=0
    amp_screen[1, 1, 0] = 0.0100546310011561 + 0.9949366333568337j
    amp_screen[0, 0, 1] = 0.1                                   # spot, path NL=0, NR=1
    amp_screen[1, 0, 1] = 0.99498743710661995
    amp_screen[1, 1, 1] = 1.0                                   # dummy row, unreachable (1,1)
    node_screen = AmplitudeNode("Screen", child=screen, parents=[nl, nr],
                                amplitudes=amp_screen, allow_impossible_parents=True)
    return QuantumBeliefNet([node_root, node_nl, node_nr, node_screen])


def _screen_probs(tn) -> np.ndarray:
    # quimb requires explicit output_inds for hyper-index networks (an index
    # shared by >2 tensors); contract returns a Tensor, use to_dense.
    rho = tn.contract(output_inds=["Screen_ket", "Screen_bra"], optimize="auto-hq")
    rho = rho.to_dense(["Screen_ket"], ["Screen_bra"])
    rho = rho / np.trace(rho)
    return np.real(np.diag(rho))


def test_double_slit_coherent_interference_cancels_spot():
    """
    With Root, NL, NR kept coherent (ket/bra wires left open), the two paths
    interfere: amplitudes -0.1 and +0.1 for the spot cancel exactly, so
    P(spot) = 0 and P(no spot) = 1.
    """
    qbn = _build_young_double_slit_qbn()
    tn = QuimbCompiler.to_decohered_tn(
        qbn, query_vars=["Screen"], coherent_vars=["Root", "NL", "NR"]
    )
    np.testing.assert_allclose(_screen_probs(tn), [0.0, 1.0], atol=1e-6)


def test_double_slit_which_path_evidence_restores_spot():
    """
    Observing the path (NL=1) decoheres the superposition: the spot survives
    with |0.1|^2 = 0.01.
    """
    qbn = _build_young_double_slit_qbn()
    ket_1 = np.array([0.0, 1.0], dtype=np.complex128)
    tn = QuimbCompiler.to_decohered_tn(
        qbn, query_vars=["Screen"], evidence={"NL": ket_1}
    )
    np.testing.assert_allclose(_screen_probs(tn), [0.01, 0.99], atol=1e-6)


def test_double_slit_latent_decoherence_restores_spot():
    """
    Default latent tracing of Root, NL, NR (no coherent_vars) destroys the
    interference: the two incoherent path contributions each give 0.5 * 0.01,
    so P(spot) = 0.01.
    """
    qbn = _build_young_double_slit_qbn()
    tn = QuimbCompiler.to_decohered_tn(qbn, query_vars=["Screen"])
    np.testing.assert_allclose(_screen_probs(tn), [0.01, 0.99], atol=1e-6)


def test_amplitude_node_impossible_parents_flag():
    """
    A zero-norm parent configuration (legacy q-fog 'zero row') must be
    rejected by strict validation, but accepted with a UserWarning when
    allow_impossible_parents=True. Partially-subnormalized rows still fail.
    """
    x = QVar("X", dim=2)
    p = QVar("P", dim=2)
    amps = np.zeros((2, 2), dtype=np.complex128)
    amps[0, 1] = 1.0  # parent config P=1 fine; P=0 is an impossible zero row

    with pytest.raises(ValueError, match="failed normalization"):
        AmplitudeNode("strict", child=x, parents=[p], amplitudes=amps)

    with pytest.warns(UserWarning, match="unreachable"):
        AmplitudeNode("lenient", child=x, parents=[p], amplitudes=amps,
                      allow_impossible_parents=True)

    half = amps.copy()
    half[0, 0] = 0.5  # partially subnormalized: still an error even with the flag
    with pytest.raises(ValueError, match="failed normalization"):
        AmplitudeNode("partial", child=x, parents=[p], amplitudes=half,
                      allow_impossible_parents=True)


def test_causal_do_intervention_severs_parents():
    """
    Applying do(M = |0>) must sever Monty's dependence on Prize P and Choice C,
    leaving P uniform [1/3, 1/3, 1/3] even when M=0 is observed.
    """
    qbn = _build_monty_hall_qbn()
    ket_0 = np.array([1.0, 0.0, 0.0], dtype=np.complex128)

    intervened_qbn = qbn.do({"M": ket_0})
    tn = QuimbCompiler.to_decohered_tn(
        intervened_qbn, query_vars=["P"], evidence={"M": ket_0}
    )
    rho_P = tn.contract(output_inds=["P_ket", "P_bra"],
                        optimize="auto-hq").to_dense(["P_ket"], ["P_bra"])
    rho_P /= np.trace(rho_P)

    np.testing.assert_allclose(np.real(np.diag(rho_P)), [1.0 / 3.0] * 3, atol=1e-6)


# =====================================================================
# 4. Noisy Quantum Markov Chain / QHMM Integration Tests
# =====================================================================

def _build_noisy_qhmm_kernel(m_in: QVar, m_out: QVar, y_out: QVar, p_flip: float = 0.2) -> QuantumMarkovNode:
    """
    Builds a 1-qubit (chi=2) Quantum Hidden Markov Model step with:
      - Coherent Hadamard rotation on latent qubit
      - Bit-flip Kraus noise (rank r=2)
      - Projective computational-basis emission (dim d=2)
    """
    H = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / np.sqrt(2.0)
    X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    I = np.eye(2, dtype=np.complex128)

    # Kraus operators for bit-flip channel after Hadamard
    E0 = np.sqrt(1.0 - p_flip) * (I @ H)
    E1 = np.sqrt(p_flip) * (X @ H)

    # Projective measurement instrument emitting y in {0, 1}
    # Shape: (d=2, r=2, chi_in=2, chi_out=2); the (in, out) layout means
    # data[y, k] holds the TRANSPOSE of the Kraus matrix (see 3.2B caution)
    K = np.zeros((2, 2, 2, 2), dtype=np.complex128)
    for y in range(2):
        proj_y = np.zeros((2, 2), dtype=np.complex128)
        proj_y[y, y] = 1.0
        K[y, 0] = (proj_y @ E0).T
        K[y, 1] = (proj_y @ E1).T

    return QuantumMarkovNode(
        name=f"step_{y_out.name}",
        mem_in=m_in,
        mem_out=m_out,
        emission=y_out,
        kraus_ops=K,
        validate=True,
    )


def test_qhmm_trajectory_probabilities_sum_to_one_and_match_quimb():
    """
    Verifies across T=3 time steps that:
      1. Sum over all 2^3 = 8 emission trajectories equals 1.0.
      2. O(T * chi^3) forward_sweep matches full quimb TN contraction to machine precision.
    """
    T = 3
    mem_vars = [QVar(f"M_{t}", dim=2) for t in range(T + 1)]
    emit_vars = [QVar(f"Y_{t}", dim=2) for t in range(T)]

    init_rho = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    steps = [
        _build_noisy_qhmm_kernel(mem_vars[t], mem_vars[t + 1], emit_vars[t], p_flip=0.15)
        for t in range(T)
    ]
    qmc = QuantumMarkovChain(init_var=mem_vars[0], init_rho=init_rho, steps=steps)

    total_prob = 0.0
    for trajectory in itertools.product([0, 1], repeat=T):
        obs_dict = {t: y_val for t, y_val in enumerate(trajectory)}

        # Method A: Fast left-to-right MPS/MPDO sweep
        rho_sweep, prob_sweep = qmc.forward_sweep(observations=obs_dict)

        # Method B: Full double-sided quimb TensorNetwork contraction
        tn = qmc.to_quimb_tn(observations=obs_dict)
        out_inds = [f"M_{T}_ket", f"M_{T}_bra"]
        rho_tn = tn.contract(output_inds=out_inds,
                             optimize="auto-hq").to_dense([out_inds[0]], [out_inds[1]])
        prob_tn = float(np.real(np.trace(rho_tn)))
        rho_tn_norm = rho_tn / prob_tn

        np.testing.assert_allclose(prob_sweep, prob_tn, atol=1e-7)
        np.testing.assert_allclose(rho_sweep, rho_tn_norm, atol=1e-7)
        total_prob += prob_sweep

    assert total_prob == pytest.approx(1.0, abs=1e-6)


def test_qhmm_stationary_state_and_spectral_gap():
    """
    Verifies that stationary_analysis finds the maximally mixed steady state
    I/2 for a depolarizing Hadamard-bitflip channel with spectral gap > 0.
    """
    m_in = QVar("M_in", dim=2)
    m_out = QVar("M_out", dim=2)
    y_out = QVar("Y", dim=2)

    kernel = _build_noisy_qhmm_kernel(m_in, m_out, y_out, p_flip=0.25)
    rho_inf, gap = QuantumMarkovChain.stationary_analysis(kernel)

    np.testing.assert_allclose(rho_inf, 0.5 * np.eye(2), atol=1e-6)
    assert 0.0 < gap <= 1.0


# =====================================================================
# 5. Barandes Stochastic-Quantum Correspondence Tests
# =====================================================================

def test_amplitude_to_gamma_is_column_stochastic():
    """|A|^2 of the Monty Hall host table is a valid column-stochastic
    transition matrix Gamma[M, (P, C)]."""
    qbn = _build_monty_hall_qbn()
    gamma_M = amplitude_to_gamma(qbn.get_node("Monty"))
    assert gamma_M.shape == (3, 9)  # child x flattened parents
    validate_column_stochastic(gamma_M)


def test_markov_to_gamma_is_column_stochastic():
    """The configuration-basis channel of a CPTP node is column-stochastic:
    sum_j Gamma[j, i] = (sum_{y,k} K^dag K)_{ii} = 1 by completeness."""
    m_in = QVar("M_in", dim=2)
    m_out = QVar("M_out", dim=2)
    y_out = QVar("Y", dim=2)
    kernel = _build_noisy_qhmm_kernel(m_in, m_out, y_out, p_flip=0.15)
    gamma = markov_to_gamma(kernel)
    assert gamma.shape == (2, 2)
    validate_column_stochastic(gamma)


def test_correspondence_indivisibility_of_hadamard_square():
    """Coherent two-step: H @ H = I, so Gamma_20 = |I|^2 = I. Composing the
    incoherent step matrices Gamma_H = |H|^2 (all entries 0.5) instead gives
    the flat maximally-mixing matrix — interference is exactly what the
    Gamma picture cannot compose. No valid stochastic intermediate factor
    exists, so the process is indivisible (Barandes)."""
    s = 1.0 / np.sqrt(2.0)
    H = np.array([[s, s], [s, -s]], dtype=np.complex128)

    gamma_step = np.abs(H) ** 2            # 0.5 everywhere
    gamma_coherent = np.abs(H @ H) ** 2    # H^2 = I -> identity

    np.testing.assert_allclose(gamma_coherent, np.eye(2), atol=1e-12)
    np.testing.assert_allclose(compose_gammas([gamma_step, gamma_step]),
                               0.5 * np.ones((2, 2)), atol=1e-12)

    report = check_indivisibility(gamma_coherent, gamma_step)
    assert not report.is_divisible


def test_correspondence_negative_intermediate_factor():
    """A stochastic-but-contractive first step Gamma_10 followed (coherently)
    by its exact inverse requires a non-stochastic intermediate: the formal
    inverse has negative entries, which check_indivisibility must surface via
    min_factor_entry < 0."""
    gamma_10 = np.array([[0.9, 0.1], [0.1, 0.9]])
    gamma_20 = np.eye(2)  # coherent reversal back to identity

    report = check_indivisibility(gamma_20, gamma_10)
    assert not report.is_divisible
    assert report.min_factor_entry < 0.0
```