"""Approximate inference via belief propagation (BP) on the compiled quimb
tensor networks.

quimb's BP contractors (``D1BP`` / ``D2BP``) require pairwise index networks,
so every compiled network is first passed through
``TensorNetwork.hyperinds_resolve()``, which inserts COPY tensors that split
each hyper index (a variable with more than one child, or a fused latent
ket/bra wire touching 4+ tensors) into pairwise bonds. On trees BP is then
exact; on loopy graphs it is the standard loopy-BP approximation.

Backend notes:

* ``D1BP`` contracts the network itself, so ``contract()`` returns the scalar
  (probability on a decohered network, amplitude on a coherent one) directly.
* ``D2BP`` contracts the network against its conjugate dual (Frobenius norm
  squared), so ``contract()`` returns ``|scalar|^2`` and we take the square
  root. It is offered for parity with quimb's API; ``D1BP`` is the default.
"""

from __future__ import annotations

import numpy as np
from autoray import numpy as anp
from quimb.tensor.belief_propagation import D1BP, D2BP

from qpgm.inference.compiler import QuimbCompiler

_BP_BACKENDS = {"D1BP": D1BP, "D2BP": D2BP}


def _safe_normalize_message(x):
    """Drop-in replacement for quimb's default 'L2phased' message normalizer
    that passes exact-zero messages through instead of producing 0/0 NaNs.

    Zero messages are legitimate in networks with deterministic zeros (e.g.
    excluded Monty-Hall door configs): they mark branches with identically
    zero amplitude, and the final scalar assembly handles them via
    ``check_zero`` in ``combine_local_contractions``.
    """
    xnrm = float(np.sum(np.abs(x) ** 2)) ** 0.5
    if xnrm == 0.0:
        return x
    sumx = complex(np.sum(x))
    if sumx != 0.0:
        if sumx.imag == 0.0:
            sumx = sumx.real
        sumx /= abs(sumx)
        xnrm *= sumx
    return x / xnrm


def _run_bp(tn, method="D1BP", max_iterations=1000, tol=5e-6, **run_opts):
    """Resolve hyper indices, run BP to convergence, return the scalar.

    For ``D2BP`` the returned value is the square root of the norm-squared
    contraction, i.e. the estimated scalar itself.
    """
    method = method.upper()
    if method not in _BP_BACKENDS:
        raise ValueError(
            f"Unknown BP method {method!r}; expected one of {list(_BP_BACKENDS)}")
    if tn.get_hyperinds():
        tn = tn.hyperinds_resolve()
    bp = _BP_BACKENDS[method](tn, normalize=_safe_normalize_message)
    bp.run(max_iterations=max_iterations, tol=tol, **run_opts)
    val = complex(bp.contract())
    if method == "D2BP":
        val = np.sqrt(val)
    return val


def estimate_evidence_bp(model, evidence, method="D1BP", coherent_vars=None,
                         **bp_opts) -> float:
    """BP estimate of P(evidence): the scalar of the decohered network with
    the evidence projectors applied."""
    tn = QuimbCompiler.to_decohered_tn(
        model, evidence=evidence, coherent_vars=coherent_vars)
    return float(np.real(_run_bp(tn, method=method, **bp_opts)))


def query_marginal_bp(model, query_var, evidence=None, method="D1BP",
                      coherent_vars=None, **bp_opts) -> np.ndarray:
    """BP estimate of the marginal P(query_var | evidence).

    Computed as one BP scalar run per query value v with an added projector
    evidence |v><v| on the query variable, then normalized. On a tree this is
    exact; on loopy graphs it inherits loopy-BP error.
    """
    var = model.get_var(query_var) if isinstance(query_var, str) else query_var
    base = dict(evidence or {})
    if var.name in base:
        raise ValueError(
            f"Query variable {var.name!r} is already clamped by evidence.")
    probs = np.empty(var.dim, dtype=np.float64)
    for v in range(var.dim):
        proj = np.zeros(var.dim, dtype=np.complex128)
        proj[v] = 1.0
        tn = QuimbCompiler.to_decohered_tn(
            model, evidence={**base, var.name: proj},
            coherent_vars=coherent_vars)
        joint = np.real(_run_bp(tn, method=method, **bp_opts))
        # A clamped configuration with identically zero joint probability
        # can surface as NaN from 0/0 normalizations inside BP; that branch
        # genuinely carries no mass, so map it to zero.
        probs[v] = joint if np.isfinite(joint) else 0.0
    probs = np.clip(probs, 0.0, None)
    total = probs.sum()
    if total <= 0.0:
        raise ValueError(
            "BP estimated a zero-mass marginal; check evidence consistency.")
    return probs / total


def estimate_amplitude_bp(model, evidence, method="D1BP", **bp_opts) -> complex:
    """BP estimate of the coherent amplitude <e|Psi> on the single-sided
    network (exact on trees)."""
    tn = QuimbCompiler.to_coherent_tn(model, evidence=evidence)
    return _run_bp(tn, method=method, **bp_opts)
