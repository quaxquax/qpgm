"""Phase 5 unit tests: constraint-preserving parameterizations and
gradient-based learning (jax)."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from qpgm.core.nodes import AmplitudeNode
from qpgm.core.validation import check_cptp, check_isometry
from qpgm.core.variables import QVar
from qpgm.graphs.dag import QuantumBeliefNet
from qpgm.inference.exact import query_posterior
from qpgm.inference.learning import (
    constrain_amplitudes,
    constrain_kraus_ops,
    fit_amplitudes,
)


def _build_binary_chain_qbn() -> QuantumBeliefNet:
    """X (root) -> Y, both binary; near-uniform tables to fit against."""
    X, Y = QVar("X", 2), QVar("Y", 2)
    return QuantumBeliefNet([
        AmplitudeNode.from_probabilities("X", child=X, parents=[],
                                         cpt=np.array([0.5, 0.5])),
        AmplitudeNode.from_probabilities("Y", child=Y, parents=[X],
                                         cpt=np.array([[0.6, 0.4],
                                                       [0.4, 0.6]])),
    ])


# ---------------------------------------------------------------------
# Constraint maps
# ---------------------------------------------------------------------

def test_constrain_amplitudes_normalizes_columns():
    rng = np.random.default_rng(0)
    raw = rng.normal(size=(2, 3, 3)) + 1j * rng.normal(size=(2, 3, 3))
    out = np.asarray(constrain_amplitudes(raw))
    check_isometry(out, "random_amplitudes")


def test_constrain_kraus_ops_enforces_cptp():
    rng = np.random.default_rng(1)
    raw = rng.normal(size=(2, 2, 2, 2)) + 1j * rng.normal(size=(2, 2, 2, 2))
    out = np.asarray(constrain_kraus_ops(raw))
    check_cptp(out, mem_in_dim=2, node_name="random_kraus")


def test_constrain_kraus_ops_fixed_point_on_manifold():
    """Polar normalization is the identity on already-CPTP data."""
    rng = np.random.default_rng(2)
    raw = rng.normal(size=(1, 3, 2, 2)) + 1j * rng.normal(size=(1, 3, 2, 2))
    on_manifold = np.asarray(constrain_kraus_ops(raw))
    twice = np.asarray(constrain_kraus_ops(on_manifold))
    np.testing.assert_allclose(twice, on_manifold, atol=1e-8)


# ---------------------------------------------------------------------
# Gradient learning: loss decreases, constraints maintained
# ---------------------------------------------------------------------

def test_fit_amplitudes_decreases_loss_and_stays_isometric():
    qbn = _build_binary_chain_qbn()
    ev = {"Y": np.array([1.0, 0.0], dtype=np.complex128)}

    _, p_before = query_posterior(qbn, ["X"], evidence=ev)
    history = fit_amplitudes(qbn, ev, lr=0.3, num_steps=50,
                             jitter=0.2, seed=0)
    _, p_after = query_posterior(qbn, ["X"], evidence=ev)

    assert history[-1] < history[0]
    assert p_after > p_before
    for node in qbn.nodes:
        check_isometry(np.asarray(node.data), node.name)


def test_fit_amplitudes_target_subset_only():
    """Only the named node's parameters move; others stay put."""
    qbn = _build_binary_chain_qbn()
    x_before = np.asarray(qbn.get_node("X").data).copy()
    ev = {"Y": np.array([1.0, 0.0], dtype=np.complex128)}

    fit_amplitudes(qbn, ev, target_nodes=["Y"], lr=0.3, num_steps=20)

    np.testing.assert_allclose(np.asarray(qbn.get_node("X").data), x_before)
    check_isometry(np.asarray(qbn.get_node("Y").data), "Y")
