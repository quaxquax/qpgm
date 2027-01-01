"""Phase 4 unit tests: exact.query_posterior end-to-end."""

import numpy as np
import pytest

from qpgm.core.nodes import AmplitudeNode
from qpgm.core.variables import QVar
from qpgm.graphs.dag import QuantumBeliefNet
from qpgm.inference.exact import compute_trace, query_posterior

from tests.test_compiler import _build_monty_hall_qbn, _build_young_double_slit_qbn


def test_query_posterior_monty_hall():
    qbn = _build_monty_hall_qbn()
    obs_M2 = np.array([0.0, 0.0, 1.0], dtype=np.complex128)
    rho, prob_evidence = query_posterior(qbn, ["P"], evidence={"M": obs_M2})

    assert prob_evidence == pytest.approx(0.5, abs=1e-9)
    np.testing.assert_allclose(np.real(np.diag(rho)),
                               [1.0 / 3.0, 2.0 / 3.0, 0.0], atol=1e-9)
    assert compute_trace(rho) == pytest.approx(1.0)


def test_query_posterior_double_slit_coherent_vs_decohered():
    qbn = _build_young_double_slit_qbn()

    rho_coh, prob_coh = query_posterior(
        qbn, ["Screen"], coherent_vars=["Root", "NL", "NR"])
    np.testing.assert_allclose(np.real(np.diag(rho_coh)), [0.0, 1.0], atol=1e-9)

    rho_dec, prob_dec = query_posterior(qbn, ["Screen"])
    np.testing.assert_allclose(np.real(np.diag(rho_dec)), [0.01, 0.99], atol=1e-9)


def test_query_posterior_multi_var_joint_density():
    """Two query vars: joint density matrix over (NL, NR) for the double slit
    with coherent paths — off-diagonals must survive."""
    qbn = _build_young_double_slit_qbn()
    ket_0 = np.array([1.0, 0.0], dtype=np.complex128)
    rho, prob = query_posterior(qbn, ["NL", "NR"], evidence={"Screen": ket_0},
                                coherent_vars=["Root", "NL", "NR"])
    # Joint over (NL, NR): dim 4 x 4; coherent superposition (|10> - |01>)/sqrt2
    assert rho.shape == (4, 4)
    assert compute_trace(rho) == pytest.approx(1.0)
    # |01><10| coherence is nonzero (interference survives)
    idx_01 = 1   # NL=0, NR=1 -> row-major index 1
    idx_10 = 2   # NL=1, NR=0 -> row-major index 2
    assert abs(rho[idx_01, idx_10]) > 0.4
