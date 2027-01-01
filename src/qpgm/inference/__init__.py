"""Inference: quimb compilation, exact/approximate contraction, and the
Barandes stochastic-quantum correspondence layer."""

from qpgm.inference.compiler import QuimbCompiler
from qpgm.inference.exact import compute_trace, query_posterior
from qpgm.inference.correspondence import (
    IndivisibilityReport,
    amplitude_to_gamma,
    check_indivisibility,
    compose_gammas,
    markov_to_gamma,
    validate_column_stochastic,
)

__all__ = [
    "QuimbCompiler",
    "compute_trace",
    "query_posterior",
    "IndivisibilityReport",
    "amplitude_to_gamma",
    "check_indivisibility",
    "compose_gammas",
    "markov_to_gamma",
    "validate_column_stochastic",
]
