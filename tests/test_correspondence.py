"""Phase 2 unit tests: Barandes stochastic-quantum correspondence layer."""

import numpy as np
import pytest

from qpgm.core.nodes import AmplitudeNode, QuantumMarkovNode
from qpgm.core.variables import QVar
from qpgm.inference.correspondence import (
    amplitude_to_gamma,
    check_indivisibility,
    compose_gammas,
    markov_to_gamma,
    validate_column_stochastic,
)


def _monty_hall_host_node() -> AmplitudeNode:
    """Classical Monty Hall host table P(M | P, C) as an AmplitudeNode."""
    P = QVar("P", dim=3)
    C = QVar("C", dim=3)
    M = QVar("M", dim=3)
    prob_M = np.zeros((3, 3, 3))
    for p in range(3):
        for c in range(3):
            valid_doors = [m for m in range(3) if m != p and m != c]
            for m in valid_doors:
                prob_M[m, p, c] = 1.0 / len(valid_doors)
    return AmplitudeNode.from_probabilities("Monty", child=M, parents=[P, C],
                                            cpt=prob_M)


def _bitflip_qhmm_kernel(p_flip: float = 0.15) -> QuantumMarkovNode:
    """Hadamard rotation + bit-flip Kraus noise + projective emission (CPTP)."""
    m_in = QVar("M_in", dim=2)
    m_out = QVar("M_out", dim=2)
    y_out = QVar("Y", dim=2)
    H = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / np.sqrt(2.0)
    X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    I = np.eye(2, dtype=np.complex128)
    E0 = np.sqrt(1.0 - p_flip) * (I @ H)
    E1 = np.sqrt(p_flip) * (X @ H)
    K = np.zeros((2, 2, 2, 2), dtype=np.complex128)  # (d, r, chi_in, chi_out)
    for y in range(2):
        proj_y = np.zeros((2, 2), dtype=np.complex128)
        proj_y[y, y] = 1.0
        # data[y,k] layout is (chi_in, chi_out), i.e. the TRANSPOSE of the
        # Kraus matrix acting as |out> = K|in> (see architecture.md 3.2B)
        K[y, 0] = (proj_y @ E0).T
        K[y, 1] = (proj_y @ E1).T
    return QuantumMarkovNode("step", mem_in=m_in, mem_out=m_out,
                             emission=y_out, kraus_ops=K)


# ---------------------------------------------------------------------
# amplitude_to_gamma
# ---------------------------------------------------------------------

def test_amplitude_to_gamma_is_column_stochastic():
    gamma_M = amplitude_to_gamma(_monty_hall_host_node())
    assert gamma_M.shape == (3, 9)  # child x flattened parents
    validate_column_stochastic(gamma_M)


def test_amplitude_to_gamma_parent_evidence_slice():
    node = _monty_hall_host_node()
    # Fix P=0, C=0: Monty is uniform over doors 1, 2
    gamma = amplitude_to_gamma(node, parent_evidence={"P": 0, "C": 0})
    np.testing.assert_allclose(gamma, [0.0, 0.5, 0.5], atol=1e-12)
    # Fix only C=1: remaining parent P stays as the column axis
    gamma2 = amplitude_to_gamma(node, parent_evidence={"C": 1})
    assert gamma2.shape == (3, 3)
    validate_column_stochastic(gamma2)


def test_amplitude_to_gamma_no_flatten():
    gamma = amplitude_to_gamma(_monty_hall_host_node(), flatten_parents=False)
    assert gamma.shape == (3, 3, 3)


def test_amplitude_to_gamma_unistochastic_hadamard():
    x = QVar("X", dim=2)
    p = QVar("P", dim=2)
    s = 1.0 / np.sqrt(2.0)
    H = np.array([[s, s], [s, -s]], dtype=np.complex128)
    node = AmplitudeNode("H", child=x, parents=[p], amplitudes=H)
    gamma = amplitude_to_gamma(node)
    np.testing.assert_allclose(gamma, 0.5 * np.ones((2, 2)), atol=1e-12)


# ---------------------------------------------------------------------
# markov_to_gamma
# ---------------------------------------------------------------------

def test_markov_to_gamma_is_column_stochastic():
    gamma = markov_to_gamma(_bitflip_qhmm_kernel())
    assert gamma.shape == (2, 2)
    validate_column_stochastic(gamma)


def test_markov_to_gamma_emission_resolved():
    node = _bitflip_qhmm_kernel(p_flip=0.2)
    g0 = markov_to_gamma(node, emission=0)
    g1 = markov_to_gamma(node, emission=1)
    g_all = markov_to_gamma(node)
    # Instrument matrices sum to the marginal channel
    np.testing.assert_allclose(g0 + g1, g_all, atol=1e-12)
    # Each emission-resolved piece is non-negative but subnormalized
    validate_column_stochastic(g0, allow_subnormalized=True)
    assert np.all(g0.sum(axis=0) <= 1.0 + 1e-9)


def test_markov_to_gamma_rejects_unknown_basis():
    with pytest.raises(ValueError, match="Unsupported basis"):
        markov_to_gamma(_bitflip_qhmm_kernel(), basis="pauli")


# ---------------------------------------------------------------------
# compose_gammas / check_indivisibility
# ---------------------------------------------------------------------

def test_compose_gammas_order_and_empty():
    g1 = np.array([[0.9, 0.1], [0.1, 0.9]])
    g2 = np.array([[0.5, 1.0], [0.5, 0.0]])
    np.testing.assert_allclose(compose_gammas([g1, g2]), g2 @ g1)
    with pytest.raises(ValueError, match="at least one"):
        compose_gammas([])


def test_correspondence_indivisibility_of_hadamard_square():
    """Coherent two-step: H @ H = I, so Gamma_20 = |I|^2 = I. Composing the
    incoherent step matrices Gamma_H = |H|^2 (all entries 0.5) instead gives
    the flat maximally-mixing matrix — interference is exactly what the
    Gamma picture cannot compose."""
    s = 1.0 / np.sqrt(2.0)
    H = np.array([[s, s], [s, -s]], dtype=np.complex128)

    gamma_step = np.abs(H) ** 2
    gamma_coherent = np.abs(H @ H) ** 2

    np.testing.assert_allclose(gamma_coherent, np.eye(2), atol=1e-12)
    np.testing.assert_allclose(compose_gammas([gamma_step, gamma_step]),
                               0.5 * np.ones((2, 2)), atol=1e-12)

    report = check_indivisibility(gamma_coherent, gamma_step)
    assert not report.is_divisible
    assert report.residual_frobenius > 1e-7


def test_correspondence_negative_intermediate_factor():
    """A stochastic-but-contractive first step followed (coherently) by its
    exact inverse requires a non-stochastic intermediate with negative
    entries."""
    gamma_10 = np.array([[0.9, 0.1], [0.1, 0.9]])
    gamma_20 = np.eye(2)

    report = check_indivisibility(gamma_20, gamma_10)
    assert not report.is_divisible
    assert report.min_factor_entry < 0.0
    assert report.residual_frobenius < 1e-7
    np.testing.assert_allclose(report.intermediate_gamma @ gamma_10,
                               gamma_20, atol=1e-9)


def test_check_indivisibility_divisible_case():
    """Ordinary classical composition factors cleanly."""
    gamma_10 = np.array([[0.8, 0.3], [0.2, 0.7]])
    gamma_21 = np.array([[0.6, 0.1], [0.4, 0.9]])
    gamma_20 = gamma_21 @ gamma_10
    report = check_indivisibility(gamma_20, gamma_10)
    assert report.is_divisible
    np.testing.assert_allclose(report.intermediate_gamma, gamma_21, atol=1e-6)


# ---------------------------------------------------------------------
# validate_column_stochastic
# ---------------------------------------------------------------------

def test_validate_column_stochastic_rejects_negatives():
    with pytest.raises(ValueError, match="negative entries"):
        validate_column_stochastic(np.array([[1.1, 0.0], [-0.1, 1.0]]))


def test_validate_column_stochastic_rejects_bad_sums():
    with pytest.raises(ValueError, match="do not sum to 1"):
        validate_column_stochastic(np.array([[0.5, 0.5], [0.4, 0.5]]))
    # ...but passes with allow_subnormalized=True
    validate_column_stochastic(np.array([[0.5, 0.5], [0.4, 0.5]]),
                               allow_subnormalized=True)
