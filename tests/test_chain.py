"""Phase 4 unit tests: QuantumMarkovChain (QHMM) forward sweep, quimb TN
parity, and stationary analysis — mirrors architecture.md section 9."""

import itertools

import numpy as np
import pytest

from qpgm.core.nodes import QuantumMarkovNode
from qpgm.core.variables import QVar
from qpgm.graphs.chain import QuantumMarkovChain


def _build_noisy_qhmm_kernel(m_in: QVar, m_out: QVar, y_out: QVar,
                             p_flip: float = 0.2) -> QuantumMarkovNode:
    """1-qubit (chi=2) QHMM step: Hadamard rotation, bit-flip Kraus noise
    (rank r=2), projective computational-basis emission (dim d=2)."""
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

    return QuantumMarkovNode(
        name=f"step_{y_out.name}",
        mem_in=m_in,
        mem_out=m_out,
        emission=y_out,
        kraus_ops=K,
        validate=True,
    )


def _build_chain(T: int = 3, p_flip: float = 0.15) -> QuantumMarkovChain:
    mem_vars = [QVar(f"M_{t}", dim=2) for t in range(T + 1)]
    emit_vars = [QVar(f"Y_{t}", dim=2) for t in range(T)]
    init_rho = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    steps = [
        _build_noisy_qhmm_kernel(mem_vars[t], mem_vars[t + 1], emit_vars[t],
                                 p_flip=p_flip)
        for t in range(T)
    ]
    return QuantumMarkovChain(init_var=mem_vars[0], init_rho=init_rho,
                              steps=steps)


# ---------------------------------------------------------------------
# Construction validation
# ---------------------------------------------------------------------

def test_init_rho_validation():
    m0 = QVar("M0", dim=2)
    with pytest.raises(ValueError, match="trace 1"):
        QuantumMarkovChain(init_var=m0, init_rho=np.eye(2))  # trace 2
    with pytest.raises(ValueError, match="init_rho shape"):
        QuantumMarkovChain(init_var=m0, init_rho=np.eye(3) / 3.0)


def test_add_step_enforces_register_continuity():
    m0 = QVar("M0", dim=2)
    wrong = QVar("WRONG", dim=2)
    m1 = QVar("M1", dim=2)
    step = QuantumMarkovNode(
        "s", mem_in=wrong, mem_out=m1,
        kraus_ops=np.eye(2, dtype=np.complex128).reshape(1, 1, 2, 2))
    with pytest.raises(ValueError, match="expects incoming memory"):
        QuantumMarkovChain(init_var=m0,
                           init_rho=np.array([[1.0, 0.0], [0.0, 0.0]]),
                           steps=[step])


# ---------------------------------------------------------------------
# Acceptance: trajectory likelihood conservation + sweep/TN parity
# ---------------------------------------------------------------------

def test_qhmm_trajectory_probabilities_sum_to_one_and_match_quimb():
    """Across T=3 steps: (1) all 2^3 trajectory likelihoods sum to 1,
    (2) the O(T*chi^3) forward sweep matches the full quimb TN contraction."""
    T = 3
    qmc = _build_chain(T=T, p_flip=0.15)
    ket_ind, bra_ind = qmc.final_mem_inds()

    total_prob = 0.0
    for trajectory in itertools.product([0, 1], repeat=T):
        obs_dict = {t: y_val for t, y_val in enumerate(trajectory)}

        # Method A: fast left-to-right MPS/MPDO sweep
        rho_sweep, prob_sweep = qmc.forward_sweep(observations=obs_dict)

        # Method B: full double-sided quimb TensorNetwork contraction
        tn = qmc.to_quimb_tn(observations=obs_dict)
        rho_tn = tn.contract(output_inds=[ket_ind, bra_ind],
                             optimize="auto-hq").to_dense([ket_ind], [bra_ind])
        prob_tn = float(np.real(np.trace(rho_tn)))
        rho_tn_norm = rho_tn / prob_tn

        np.testing.assert_allclose(prob_sweep, prob_tn, atol=1e-7)
        np.testing.assert_allclose(rho_sweep, rho_tn_norm, atol=1e-7)
        total_prob += prob_sweep

    assert total_prob == pytest.approx(1.0, abs=1e-6)


def test_forward_sweep_unobserved_is_trace_preserving():
    """With no observations the channel is CPTP: final rho has trace 1."""
    qmc = _build_chain(T=4, p_flip=0.3)
    rho, prob = qmc.forward_sweep()
    assert prob == pytest.approx(1.0, abs=1e-9)
    assert np.real(np.trace(rho)) == pytest.approx(1.0, abs=1e-9)


# ---------------------------------------------------------------------
# Acceptance: stationary state & spectral gap
# ---------------------------------------------------------------------

def test_qhmm_stationary_state_and_spectral_gap():
    """Hadamard-bitflip channel with projective emission, p=0.25.

    rho_inf = I/2 (the channel is unital). The spectral gap is 1.0, not
    1 - 2p: the projective emission fully dephases the output each step, so
    on the traceless block the transfer map is nilpotent (X -> (1-2p) Z,
    Z -> 0) with spectrum {1, 0, 0, 0}."""
    m_in = QVar("M_in", dim=2)
    m_out = QVar("M_out", dim=2)
    y_out = QVar("Y", dim=2)

    kernel = _build_noisy_qhmm_kernel(m_in, m_out, y_out, p_flip=0.25)
    rho_inf, gap = QuantumMarkovChain.stationary_analysis(kernel)

    np.testing.assert_allclose(rho_inf, 0.5 * np.eye(2), atol=1e-6)
    assert gap == pytest.approx(1.0, abs=1e-6)


def test_stationary_analysis_rejects_heterogeneous_dims():
    m_in = QVar("M_in", dim=2)
    m_out = QVar("M_out", dim=4)
    # embed I_2 as isometry into 4-dim output: columns orthonormal
    K = np.zeros((1, 1, 2, 4), dtype=np.complex128)
    K[0, 0, :, :2] = np.eye(2)
    kernel = QuantumMarkovNode("embed", mem_in=m_in, mem_out=m_out, kraus_ops=K)
    with pytest.raises(ValueError, match="mem_in.dim == mem_out.dim"):
        QuantumMarkovChain.stationary_analysis(kernel)
