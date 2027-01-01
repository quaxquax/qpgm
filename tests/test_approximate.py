"""Phase 5 unit tests: belief-propagation approximate inference.

On trees BP is exact; on the loopy diamond graph BP marginals remain close
to the exact posterior (the evidence scalar itself carries the loopy error).
"""

import numpy as np
import pytest

from qpgm.core.nodes import AmplitudeNode
from qpgm.core.variables import QVar
from qpgm.graphs.dag import QuantumBeliefNet
from qpgm.inference.approximate import (
    estimate_amplitude_bp,
    estimate_evidence_bp,
    query_marginal_bp,
)
from qpgm.inference.compiler import QuimbCompiler
from qpgm.inference.exact import query_posterior

from tests.test_compiler import _build_monty_hall_qbn

OBS_M2 = np.array([0.0, 0.0, 1.0], dtype=np.complex128)


def _build_diamond_qbn() -> QuantumBeliefNet:
    """Loopy diamond: A -> B, A -> C, (B, C) -> D (one undirected loop)."""
    A, B, C, D = (QVar(n, 2) for n in "ABCD")

    def noisy_copy(name, child, parent, eps):
        cpt = np.array([[1 - eps, eps], [eps, 1 - eps]])
        return AmplitudeNode.from_probabilities(
            name, child=child, parents=[parent], cpt=cpt)

    cpt_D = np.array([[[0.9, 0.6], [0.4, 0.1]],
                      [[0.1, 0.4], [0.6, 0.9]]])
    return QuantumBeliefNet([
        AmplitudeNode.from_probabilities("A", child=A, parents=[],
                                         cpt=np.array([0.5, 0.5])),
        noisy_copy("B", B, A, 0.1),
        noisy_copy("C", C, A, 0.2),
        AmplitudeNode.from_probabilities("D", child=D, parents=[B, C],
                                         cpt=cpt_D),
    ])


# ---------------------------------------------------------------------
# Tree networks: BP is exact
# ---------------------------------------------------------------------

def test_evidence_bp_exact_on_tree():
    qbn = _build_monty_hall_qbn()
    assert estimate_evidence_bp(qbn, {"M": OBS_M2}) == pytest.approx(0.5,
                                                                     abs=1e-5)


def test_evidence_bp_d2bp_matches_d1bp():
    """D2BP contracts TN against its dual; the wrapper square-roots back."""
    qbn = _build_monty_hall_qbn()
    assert estimate_evidence_bp(qbn, {"M": OBS_M2},
                                method="D2BP") == pytest.approx(0.5, abs=1e-5)


def test_marginal_bp_exact_on_tree():
    qbn = _build_monty_hall_qbn()
    marg = query_marginal_bp(qbn, "P", evidence={"M": OBS_M2})
    np.testing.assert_allclose(marg, [1.0 / 3.0, 2.0 / 3.0, 0.0], atol=1e-5)


def test_amplitude_bp_matches_exact_contraction():
    qbn = _build_monty_hall_qbn()
    amp_bp = estimate_amplitude_bp(qbn, {"M": OBS_M2})
    amp_exact = QuimbCompiler.to_coherent_tn(
        qbn, evidence={"M": OBS_M2}).contract()
    assert amp_bp == pytest.approx(amp_exact, abs=1e-6)


# ---------------------------------------------------------------------
# Loopy network: marginals stay close to exact
# ---------------------------------------------------------------------

def test_marginal_bp_loopy_diamond_close_to_exact():
    qbn = _build_diamond_qbn()
    ev = {"D": np.array([0.0, 1.0], dtype=np.complex128)}
    rho, _ = query_posterior(qbn, ["A"], evidence=ev)
    exact_marg = np.real(np.diag(rho))
    bp_marg = query_marginal_bp(qbn, "A", evidence=ev)
    assert np.max(np.abs(exact_marg - bp_marg)) < 1e-2


# ---------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------

def test_unknown_method_rejected():
    qbn = _build_monty_hall_qbn()
    with pytest.raises(ValueError, match="Unknown BP method"):
        estimate_evidence_bp(qbn, {"M": OBS_M2}, method="D3BP")


def test_marginal_rejects_clamped_query_var():
    qbn = _build_monty_hall_qbn()
    with pytest.raises(ValueError, match="already clamped"):
        query_marginal_bp(qbn, "M", evidence={"M": OBS_M2})
