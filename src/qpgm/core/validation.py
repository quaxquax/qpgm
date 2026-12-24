"""Standalone invariant checks: isometry and CPTP completeness."""

import warnings

from autoray import numpy as anp  # lazy numpy-namespace dispatcher (backend agnostic)


def check_isometry(data, node_name: str, atol: float = 1e-6,
                   allow_impossible_parents: bool = False) -> None:
    """Verifies sum_{child} |A(child | parents)|^2 == 1 for every parent config.

    Index 0 of `data` is the child axis; all remaining axes are parents.

    With allow_impossible_parents=True, parent configurations whose norm is
    exactly zero (legacy quantum-fog "zero rows" for unreachable configs) are
    permitted and emit a UserWarning; partially-subnormalized configs are still
    rejected.
    """
    probs = anp.abs(data) ** 2
    norm = anp.sum(probs, axis=0)  # one norm per parent configuration
    if allow_impossible_parents:
        zero = anp.abs(norm) <= atol
        if anp.any(zero):
            warnings.warn(
                f"Node '{node_name}' has zero-norm parent configs "
                "(treated as unreachable)", UserWarning)
        bad = (anp.abs(norm - 1.0) > atol) & ~zero
        if anp.any(bad):
            raise ValueError(f"Node '{node_name}' failed normalization")
    else:
        diff = anp.max(anp.abs(norm - 1.0))
        if float(diff) > atol:
            raise ValueError(
                f"Node '{node_name}' failed normalization (max err: {diff:.2e})")


def check_cptp(data, mem_in_dim: int, node_name: str, atol: float = 1e-6) -> None:
    """Verifies sum_{y, k} K_{y,k}^dagger K_{y,k} == I_{chi_in}.

    `data` has index order (emission_y, kraus_k, mem_in, mem_out).
    """
    gram = anp.einsum("ykab,ykcb->ac", anp.conj(data), data)
    eye = anp.eye(mem_in_dim, dtype=gram.dtype, like=gram)
    diff = anp.max(anp.abs(gram - eye))
    if float(diff) > atol:
        raise ValueError(
            f"Node '{node_name}' violates CPTP completeness (max err: {diff:.2e})")
