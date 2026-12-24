"""Inference: quimb compilation, exact/approximate contraction, and the
Barandes stochastic-quantum correspondence layer."""

from qpgm.inference.correspondence import (
    IndivisibilityReport,
    amplitude_to_gamma,
    check_indivisibility,
    compose_gammas,
    markov_to_gamma,
    validate_column_stochastic,
)

__all__ = [
    "IndivisibilityReport",
    "amplitude_to_gamma",
    "check_indivisibility",
    "compose_gammas",
    "markov_to_gamma",
    "validate_column_stochastic",
]
