"""Exact inference: posterior density matrices and evidence likelihoods
via cotengra-backed quimb contraction."""

import numpy as np
from numpy.typing import ArrayLike

from qpgm.graphs.base import GraphicalModel
from qpgm.inference.compiler import QuimbCompiler


def compute_trace(rho: np.ndarray, query_vars: list[str] | None = None) -> float:
    """Trace of a (possibly multi-query-var) density matrix.

    `rho` is 2D with the joint ket configurations on axis 0 and the joint
    bra configurations on axis 1, so the plain matrix trace already sums
    over all query ket/bra pairs.
    """
    return float(np.real(np.trace(rho)))


def query_posterior(
    model: GraphicalModel,
    query_vars: list[str],
    evidence: dict[str, ArrayLike] | None = None,
    coherent_vars: list[str] | None = None,
    optimize: str = "auto-hq",
) -> tuple[np.ndarray, float]:
    """
    Returns (rho_query_normalized, P(evidence)): the reduced density matrix
    over `query_vars` (reshaped 2D as joint-ket x joint-bra) conditioned on
    `evidence`, plus the evidence likelihood.
    """
    tn = QuimbCompiler.to_decohered_tn(
        model, query_vars=query_vars, evidence=evidence,
        coherent_vars=coherent_vars)

    ket_inds = [f"{v}_ket" for v in query_vars]
    bra_inds = [f"{v}_bra" for v in query_vars]
    rho_unnorm = tn.contract(output_inds=ket_inds + bra_inds,
                             optimize=optimize).to_dense(ket_inds, bra_inds)

    prob_evidence = compute_trace(rho_unnorm, query_vars)
    return rho_unnorm / prob_evidence, prob_evidence
