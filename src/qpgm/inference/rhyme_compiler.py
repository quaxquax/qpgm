"""Rhyme (RhymeQ) backend: compile a QuantumBeliefNet into a Rhyme sampling
program.

The real Rhyme beta SDK (`rhyme`) is an imperative, branch-amplitude
language: `quint` objects hold superpositions over integer basis values and
are manipulated with `combine` (unitary 2x2 mixing of paired branches),
`add_phase` (per-branch phase rotation), `measure` and `observe` (collapse
and renormalize). There is no gate model, so this compiler *synthesizes*
every AmplitudeNode from those primitives:

* **Root nodes** (state preparation): a cascade of `combine` calls mixing
  basis value 0 with k = 1..d-1, accumulating the target magnitudes,
  followed by one `add_phase` for the complex phases.
* **Child nodes** (conditional tables): the same cascade run once per
  parent configuration, with `pair`/`lr`/`rot_angle` functions that act only
  on branches matching that configuration (Rhyme's natural extension of
  functions over joint basis values). Zero-norm columns (structural zeros)
  are skipped.
* **Decoherence**: latent variables not listed in `query_vars`,
  `evidence`, or `coherent_vars` are collapsed with `measure`.
* **Evidence**: classical index evidence is handled by shot-level
  post-selection (returned in `RhymeSampler.postselect`). Superposition
  (state-vector) evidence |psi> is first rotated to |0> by an uncompute
  unitary synthesized as Givens-style 2x2 `combine` rotations, then
  post-selected on 0.
* **Coherent latents**: variables listed in `coherent_vars` (and not
  in `query_vars` or `evidence`) are projected onto the equal sum
  ``sum_x <x|`` by applying a Hadamard layer ``H^{⊗k}`` (via `combine`)
  over their ``k = max(1, (dim - 1).bit_length())`` bits and
  post-selecting on 0. Unlike inverse state preparation ``U†`` (which
  weights branches by ``|psi(x)|^2``), Hadamard projection yields the
  exact Feynman/Tucci path sum ``sum_x psi(x) ...`` for arbitrary
  non-uniform and complex-valued CPAs.

`import rhyme` happens lazily inside `compile_qbn`, so tests may inject a
mock module into `sys.modules` when the real (Linux-only) SDK is absent.
"""

import itertools
from collections import deque

import numpy as np

_TOL = 1e-12
_INV_SQRT2 = float(1.0 / np.sqrt(2.0))


def _cascade_steps(amps: np.ndarray):
    """Yield (k, u11, u12, u21, u22) combine steps preparing
    sum_x amps[x] |x> from |0>, mixing basis values 0 and k per step."""
    mags = np.abs(amps)
    r_prev = 1.0  # magnitude currently parked on basis value 0
    for k in range(1, len(amps)):
        m_k = mags[k]
        if m_k < _TOL:
            continue
        u21 = m_k / r_prev
        u11 = float(np.sqrt(max(0.0, 1.0 - u21 ** 2)))
        # new_0 = u11 * a_0  (r_prev -> r_next),  new_k = u21 * a_0 = m_k
        yield k, u11, -u21, u21, u11
        r_prev = float(np.sqrt(max(0.0, r_prev ** 2 - m_k ** 2)))


def _uncompute_steps(vec: np.ndarray):
    """Yield (k, u11, u12, u21, u22) combine steps rotating |vec> to |0>
    (Givens-style two-level rotations, applied highest k first)."""
    v = np.asarray(vec, dtype=np.complex128).copy()
    norm = np.linalg.norm(v)
    if norm < _TOL:
        raise ValueError("Evidence state vector cannot have zero norm.")
    v /= norm
    for k in range(len(v) - 1, 0, -1):
        a, b = v[0], v[k]
        n = np.sqrt(abs(a) ** 2 + abs(b) ** 2)
        if n < _TOL:
            continue
        # new_left(0) = (conj(a)*a + conj(b)*b)/n = n;  new_right(k) = 0
        yield k, np.conj(a) / n, np.conj(b) / n, -b / n, a / n
        v[0], v[k] = n, 0.0


class RhymeSampler:
    """A compiled Rhyme program: call :meth:`run` to draw shots.

    Each shot either passes all post-selections (classical evidence,
    uncomputed superposition evidence, and the Hadamard projection of
    coherent latents onto ``sum_x <x|``) or is rejected; `run` returns
    only accepted shots.

    Attributes:
        postselect: evidence as {var_name: computational-basis index}
            (state-vector evidence is pre-rotated to 0).
        acceptance_rate: fraction of accepted shots after the last `run`
            (P(evidence) when no coherent latents are projected out).
    """

    def __init__(self, program, postselect):
        self._program = program
        self.postselect = dict(postselect)
        self.acceptance_rate: float | None = None

    def run(self, shots: int) -> list[dict[str, int]]:
        """Execute the program `shots` times; return accepted outcome dicts."""
        accepted = []
        for _ in range(int(shots)):
            outcome, ok = self._program()
            if ok:
                accepted.append(outcome)
        self.acceptance_rate = len(accepted) / int(shots)
        return accepted


class RhymeCompiler:
    """Compiles a QuantumBeliefNet DAG into a Rhyme sampling program."""

    @staticmethod
    def _topological_order(qbn) -> list[str]:
        in_degree = {n.child.name: len(n.parents) for n in qbn.nodes}
        children = {}
        for n in qbn.nodes:
            for p in n.parents:
                children.setdefault(p.name, []).append(n.child.name)
        queue = deque(sorted(k for k, d in in_degree.items() if d == 0))
        order = []
        while queue:
            u = queue.popleft()
            order.append(u)
            for w in sorted(children.get(u, [])):
                in_degree[w] -= 1
                if in_degree[w] == 0:
                    queue.append(w)
        if len(order) != len(in_degree):
            raise ValueError("QuantumBeliefNet contains a cycle.")
        return order

    @classmethod
    def compile_qbn(cls, qbn, query_vars, evidence=None,
                    coherent_vars=None) -> RhymeSampler:
        """Compile `qbn` to a RhymeSampler.

        Args:
            qbn: the QuantumBeliefNet to compile.
            query_vars: variables observed and returned per shot.
            evidence: {var_name: int} for computational-basis evidence
                (shot post-selection) or {var_name: np.ndarray} for
                superposition (state-vector) evidence, implemented by an
                uncompute rotation to |0> plus post-selection on 0.
            coherent_vars: variables left unmeasured (interference survives);
                every other latent is measured to decohere it.
        """
        import rhyme  # resolved at call time: real SDK or injected mock

        evidence = dict(evidence or {})
        coherent = set(coherent_vars or [])
        order = cls._topological_order(qbn)
        var_dims = {name: qbn.get_node(name).child.dim for name in order}

        for qv in query_vars:
            if qv not in var_dims:
                raise KeyError(f"Query variable {qv!r} not in the network.")
        for ev in evidence:
            if ev not in var_dims:
                raise KeyError(f"Evidence variable {ev!r} not in the network.")

        postselect, uncompute = {}, {}
        for name, val in evidence.items():
            if isinstance(val, (int, np.integer)):
                if not 0 <= int(val) < var_dims[name]:
                    raise ValueError(
                        f"Evidence index {val} out of bounds for {name!r}.")
                postselect[name] = int(val)
            else:
                vec = np.asarray(val, dtype=np.complex128)
                if vec.shape != (var_dims[name],):
                    raise ValueError(
                        f"Evidence vector for {name!r} must have shape "
                        f"({var_dims[name]},), got {vec.shape}.")
                uncompute[name] = list(_uncompute_steps(vec))
                postselect[name] = 0

        node_specs = []
        for name in order:
            node = qbn.get_node(name)
            node_specs.append((
                name,
                node.child.dim,
                [p.name for p in node.parents],
                np.asarray(node.data, dtype=np.complex128),
            ))

        measured_end = list(dict.fromkeys(list(query_vars) + list(evidence)))
        decohere = [n for n in order
                    if n not in set(measured_end) and n not in coherent]
        # Coherent latents (kept out of query/evidence) are projected onto the
        # uniform bra sum_x <x| via H^{⊗k} + post-selection on 0. This gives
        # the exact Feynman/Tucci sum over arbitrary non-uniform and complex
        # branch amplitudes (whereas U† would weight branches by |psi|^2).
        erase = [n for n in reversed(order)
                 if n in coherent and n not in set(measured_end)]

        def program():
            regs = {name: rhyme.quint(size=0) for name in order}

            for name, dim, parent_names, amps in node_specs:
                reg = regs[name]
                if not parent_names:
                    _prepare_column(rhyme, [], reg, (), amps)
                else:
                    pregs = [regs[p] for p in parent_names]
                    parent_dims = [var_dims[p] for p in parent_names]
                    for pi in itertools.product(
                            *(range(d) for d in parent_dims)):
                        col = amps[(slice(None),) + pi]
                        if np.linalg.norm(col) < _TOL:
                            continue  # structural zero: unreachable config
                        _prepare_column(rhyme, pregs, reg, pi, col)

            # Decohere latents (which-path measurement destroys interference)
            for name in decohere:
                rhyme.measure(lambda v: v, regs[name])

            # Project coherent latents onto sum_x <x| via H^{⊗k} + postselect 0.
            # Unused basis states >= dim have amplitude 0 and do not contribute.
            accept_targets = {}
            for name in erase:
                bit_width = max(1, (var_dims[name] - 1).bit_length())
                reg = regs[name]
                for b in range(bit_width):
                    mask = 1 << b
                    rhyme.combine(
                        _INV_SQRT2,
                        _INV_SQRT2,
                        _INV_SQRT2,
                        -_INV_SQRT2,
                        lambda v, _m=mask: v ^ _m,
                        lambda v, _m=mask: (v & _m) == 0,
                        reg,
                    )
                accept_targets[name] = 0

            # Uncompute superposition evidence: |psi> -> |0>
            for name, steps in uncompute.items():
                reg = regs[name]
                for k, u11, u12, u21, u22 in steps:
                    rhyme.combine(
                        u11, u12, u21, u22,
                        _mk_single_pair(k), _mk_single_lr(), reg)
            for name, val in evidence.items():
                accept_targets[name] = postselect[name]

            # Acceptance observation (evidence + erasure checks)
            results, ok = {}, True
            for name, target in accept_targets.items():
                val = rhyme.observe(regs[name])
                if name in measured_end:
                    results[name] = val
                if val != target:
                    ok = False

            # Final observation of the remaining query variables
            remaining = [v for v in measured_end if v not in results]
            vals = rhyme.observe(*[regs[v] for v in remaining]) if remaining \
                else ()
            if len(remaining) == 1:
                vals = (vals,)
            results.update(zip(remaining, vals))
            return {v: results[v] for v in measured_end}, ok

        return RhymeSampler(program, postselect)


def _mk_single_pair(k):
    """pair() for one register: swap basis values 0 and k, fix the rest."""
    def pair(v):
        if v == 0:
            return k
        if v == k:
            return 0
        return v
    return pair


def _mk_single_lr():
    """lr() marking basis value 0 as the left member of each pair."""
    return lambda v: v == 0


def _prepare_column(rhyme, pregs, reg, pi, amps):
    """Run the amplitude cascade for one node column.

    With no parents (pregs empty, pi == ()), prepares sum_x amps[x] |x> on
    reg unconditionally. Otherwise the combine/phase callables act only on
    joint branches where the parent registers hold configuration pi.
    """
    n_ctrl = len(pregs)

    for k, u11, u12, u21, u22 in _cascade_steps(amps):
        if n_ctrl == 0:
            rhyme.combine(u11, u12, u21, u22,
                          _mk_single_pair(k), _mk_single_lr(), reg)
        else:
            def pair(*args, _pi=pi, _k=k):
                *pv, cv = args
                if tuple(pv) != _pi:
                    return tuple(args)
                if cv == 0:
                    return (*_pi, _k)
                if cv == _k:
                    return (*_pi, 0)
                return tuple(args)

            rhyme.combine(u11, u12, u21, u22, pair,
                          lambda *args: args[-1] == 0, *pregs, reg)

    phases = np.angle(amps)
    if not np.any(np.abs(phases) > _TOL):
        return
    if n_ctrl == 0:
        rhyme.add_phase(lambda v, _ph=phases: float(_ph[v]), reg)
    else:
        def rot_angle(*args, _pi=pi, _ph=phases):
            *pv, cv = args
            return float(_ph[cv]) if tuple(pv) == _pi else 0.0

        rhyme.add_phase(rot_angle, *pregs, reg)
