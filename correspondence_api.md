# `qpgm.inference.correspondence` API Sketch

This document specifies a proposed `src/qpgm/inference/correspondence.py` module for exposing Barandes-style unistochastic transition matrices ($\Gamma$) and indivisibility diagnostics from `qpgm`'s `AmplitudeNode` and `QuantumMarkovNode` abstractions.

## Key Design Choices

* **Column-stochastic convention:** `QuantumMarkovNode` stores Kraus operators with shape `(d, r, chi_in, chi_out)`, and `AmplitudeNode` stores conditional amplitudes as `(child, parent_1, ...)`. Exposing `Gamma[out_idx, in_idx]` matches standard column-stochastic evolution $p_{\text{out}} = \Gamma p_{\text{in}}$ (and aligns with `forward_sweep`'s `mem_in -> mem_out` direction).
* **Exact vs. approximate $\Gamma$:**
  * For an `AmplitudeNode` with a single parent (or flattened parent configurations), $|A(x \mid \text{pa})|^2$ is directly a unistochastic/isometric transition matrix. For multi-parent nodes, you can either reshape parent axes into one index or condition on fixed parent values.
  * For a `QuantumMarkovNode`, the full channel is a CPTP map $\mathcal{E}(\rho) = \sum_{y,k} K_{y,k}\rho K_{y,k}^\dagger$, not necessarily a single unitary $\Theta$. The module therefore separates:
    1. `amplitude_to_gamma` (direct $|\Theta|^2$ from `AmplitudeNode`),
    2. `markov_to_gamma` (computational/configuration-basis transition matrix $\Gamma_{j,i} = \langle j | \mathcal{E}(|i\rangle\langle i|) | j \rangle$, optionally emission-resolved), and
    3. `check_indivisibility` (checking non-negativity of a candidate intermediate factor $\Gamma_{2 \leftarrow 1}$ in $\Gamma_{3 \leftarrow 1} \approx \Gamma_{3 \leftarrow 2}\Gamma_{2 \leftarrow 1}$).

---

## Module Sketch (`src/qpgm/inference/correspondence.py`)

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from autoray import numpy as anp
import numpy as np

from qpgm.core.nodes import AmplitudeNode, QuantumMarkovNode


@dataclass(frozen=True)
class IndivisibilityReport:
    """Diagnostics for whether Gamma_31 factors through a valid stochastic Gamma_21."""

    is_divisible: bool
    min_factor_entry: float
    residual_frobenius: float
    intermediate_gamma: np.ndarray | None


def amplitude_to_gamma(
    node: AmplitudeNode,
    *,
    parent_evidence: dict[str, int] | None = None,
    flatten_parents: bool = True,
) -> np.ndarray:
    """
    Convert an AmplitudeNode into a stochastic transition matrix Gamma[child, parent_cfg]
    via elementwise squared modulus |A|^2.

    If `parent_evidence` is given, slices those parent axes first; otherwise, if
    `flatten_parents=True`, collapses all remaining parent dimensions into one column axis.
    """
    data = np.asarray(node.data)  # shape: (d_child, d_p1, d_p2, ...)
    parent_evidence = parent_evidence or {}

    remaining_parents = list(node.parents)
    slices: list[slice | int] = [slice(None)]
    for parent in node.parents:
        if parent.name in parent_evidence:
            slices.append(int(parent_evidence[parent.name]))
            remaining_parents.remove(parent)
        else:
            slices.append(slice(None))

    sliced = data[tuple(slices)]
    gamma = np.abs(sliced) ** 2

    if not flatten_parents or len(remaining_parents) <= 1:
        return gamma

    child_dim = gamma.shape[0]
    parent_dim = int(np.prod(gamma.shape[1:]))
    return gamma.reshape((child_dim, parent_dim))


def markov_to_gamma(
    node: QuantumMarkovNode,
    *,
    emission: int | None = None,
    basis: Literal["computational"] = "computational",
) -> np.ndarray:
    """
    Extract a column-stochastic configuration-basis transition matrix
    Gamma[out_idx, in_idx] = <out_idx | E(|in_idx><in_idx|) | out_idx>
    from a QuantumMarkovNode's Kraus representation.

    When `emission` is None, marginalizes over all emissions y and Kraus indices k.
    When `emission` is an int, returns the unnormalized instrument matrix Gamma^(y)
    such that sum_y Gamma^(y) is column-stochastic.
    """
    if basis != "computational":
        raise ValueError(f"Unsupported basis '{basis}'.")

    K = np.asarray(node.data)  # (d, r, chi_in, chi_out)
    if emission is not None:
        K = K[emission : emission + 1]

    # Diagonal-to-diagonal channel probabilities: |K_{y, r, i, j}|^2 summed over y, r.
    # Transpose to (chi_out, chi_in) so Gamma[j, i] maps in_i -> out_j.
    probs = np.sum(np.abs(K) ** 2, axis=(0, 1))  # (chi_in, chi_out)
    return np.asarray(probs.T, dtype=np.float64)


def compose_gammas(gammas: list[np.ndarray]) -> np.ndarray:
    """Compose a time-ordered sequence [Gamma_10, Gamma_21, ...] -> Gamma_n0."""
    if not gammas:
        raise ValueError("Expected at least one Gamma matrix.")
    acc = np.asarray(gammas[0], dtype=np.float64)
    for g in gammas[1:]:
        acc = np.asarray(g, dtype=np.float64) @ acc
    return acc


def check_indivisibility(
    gamma_20: np.ndarray,
    gamma_10: np.ndarray,
    *,
    tol: float = 1e-7,
    rcond: float = 1e-10,
) -> IndivisibilityReport:
    """
    Test whether Gamma_20 factors as Gamma_21 @ Gamma_10 with a valid
    (entrywise non-negative, column-stochastic) intermediate matrix Gamma_21.
    """
    g20 = np.asarray(gamma_20, dtype=np.float64)
    g10 = np.asarray(gamma_10, dtype=np.float64)

    # Solve g20 ≈ g21 @ g10  <=>  (g10.T @ g21.T) ≈ g20.T
    g21_est, _, _, _ = np.linalg.lstsq(g10.T, g20.T, rcond=rcond)
    g21_est = g21_est.T

    residual = float(np.linalg.norm(g20 - g21_est @ g10, ord="fro"))
    min_entry = float(np.min(g21_est))
    col_sums_ok = np.allclose(np.sum(g21_est, axis=0), 1.0, atol=tol)
    is_divisible = (min_entry >= -tol) and col_sums_ok and (residual <= tol)

    return IndivisibilityReport(
        is_divisible=is_divisible,
        min_factor_entry=min_entry,
        residual_frobenius=residual,
        intermediate_gamma=g21_est,
    )


def validate_column_stochastic(
    gamma: np.ndarray,
    *,
    atol: float = 1e-6,
    allow_subnormalized: bool = False,
) -> None:
    """Verify non-negativity and (optionally) unit column sums for a Gamma matrix."""
    arr = np.asarray(gamma, dtype=np.float64)
    if np.any(arr < -atol):
        raise ValueError(f"Gamma has negative entries (min={arr.min():.2e}).")
    if not allow_subnormalized:
        col_sums = np.sum(arr, axis=0)
        if not np.allclose(col_sums, 1.0, atol=atol):
            raise ValueError("Gamma columns do not sum to 1.")
```

---

## Wiring Into `qpgm`

* **`qpgm/inference/__init__.py`:** Re-export `amplitude_to_gamma`, `markov_to_gamma`, `compose_gammas`, `check_indivisibility`, and `IndivisibilityReport`.
* **`tests/test_correspondence.py`:**
  * Verify `validate_column_stochastic(amplitude_to_gamma(node_M))` on the Monty Hall `Monty` node.
  * Verify `emission=None` column sums on the noisy QHMM kernel (`markov_to_gamma`).
  * Run a 2-step Hadamard/interference chain through `compose_gammas` and `check_indivisibility` to confirm `is_divisible is False` when `min_factor_entry < 0`.
