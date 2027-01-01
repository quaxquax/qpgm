"""Phase 5: differentiable learning with constraint-preserving
parameterizations (jax).

Every trainable tensor is held as an UNCONSTRAINED raw array; a constraint
map projects it onto the physical manifold before it enters the network, so
gradient descent in raw space never leaves the set of valid models:

* ``AmplitudeNode``: per-parent-config isometry (unit column norms),
  enforced by normalizing each column over the child axis.
* ``QuantumMarkovNode``: CPTP completeness ``sum_{y,k} K[y,k]^dag K[y,k] = I``,
  enforced by the polar normalization ``M -> M (M^dag M)^{-1/2}`` on the
  stacked matrix ``M[(y,k,chi_out), chi_in] = data[y,k]`` (equivalent to
  normalizing the Choi state to unit output trace).
"""

from __future__ import annotations

import numpy as np

try:
    import jax
    import jax.numpy as jnp
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "qpgm.inference.learning requires jax; install with `pip install jax`."
    ) from exc

# Node data is complex128; keep jax in 64-bit so fitted parameters stay
# consistent with the rest of the library.
jax.config.update("jax_enable_x64", True)

from qpgm.inference.compiler import QuimbCompiler


def constrain_amplitudes(raw):
    """Project raw (child, *parents) amplitudes onto per-parent-config unit
    columns (the isometry manifold). Zero columns pass through unchanged."""
    norm = jnp.sqrt(jnp.sum(jnp.abs(raw) ** 2, axis=0, keepdims=True))
    safe = jnp.where(norm > 0, norm, jnp.ones_like(norm))
    return raw / safe


def constrain_kraus_ops(raw):
    """Project raw (d, r, chi_in, chi_out) Kraus data onto the CPTP manifold
    via polar normalization of the stacked matrix. Already-CPTP data is
    (numerically) a fixed point."""
    d, r, chi_in, chi_out = raw.shape
    M = raw.transpose(0, 1, 3, 2).reshape(d * r * chi_out, chi_in)
    gram = M.conj().T @ M
    evals, evecs = jnp.linalg.eigh(gram)
    inv_sqrt = (evecs / jnp.sqrt(jnp.maximum(evals, 1e-14))[None, :]
                ) @ evecs.conj().T
    Mn = M @ inv_sqrt
    return Mn.reshape(d, r, chi_out, chi_in).transpose(0, 1, 3, 2)


def fit_amplitudes(model, evidence, target_nodes=None, lr=0.1, num_steps=100,
                   jitter=0.0, seed=0, optimize="auto-hq"):
    """Gradient descent on -log P(evidence) over AmplitudeNode parameters.

    Raw parameters are initialized from the nodes' current amplitudes (plus
    optional Gaussian ``jitter``); every gradient step re-projects through
    :func:`constrain_amplitudes`, so every iterate is a valid QuantumBeliefNet.

    Mutates the target nodes' ``data`` in place to the fitted amplitudes and
    returns the list of per-step loss values.
    """
    if target_nodes is None:
        targets = [n for n in model.nodes]
    else:
        targets = [model.get_node(n) if isinstance(n, str) else n
                   for n in target_nodes]
    rng = np.random.default_rng(seed)
    raws = {}
    for n in targets:
        init = np.asarray(n.data, dtype=np.complex128)
        if jitter:
            init = init + jitter * rng.normal(size=init.shape)
        raws[n.name] = jnp.asarray(init)

    def loss_fn(raw_params):
        for n in targets:
            n.data = constrain_amplitudes(raw_params[n.name])
        tn = QuimbCompiler.to_decohered_tn(model, evidence=evidence)
        p = tn.contract(output_inds=[], optimize=optimize)
        return -jnp.log(jnp.real(p))

    value_and_grad = jax.jit(jax.value_and_grad(loss_fn))
    history = []
    for _ in range(num_steps):
        val, grads = value_and_grad(raws)
        history.append(float(val))
        raws = {k: v - lr * grads[k] for k, v in raws.items()}

    for n in targets:
        n.data = np.asarray(constrain_amplitudes(raws[n.name]))
    return history
