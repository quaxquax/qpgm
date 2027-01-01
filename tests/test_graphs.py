"""Phase 3 unit tests: QuantumBeliefNet graph container."""

import numpy as np
import pytest

from qpgm.core.nodes import AmplitudeNode
from qpgm.core.variables import QVar
from qpgm.graphs.dag import QuantumBeliefNet


def _root(name, dim=2, amps=None):
    v = QVar(name, dim=dim)
    if amps is None:
        amps = np.full(dim, 1.0 / np.sqrt(dim), dtype=np.complex128)
    return AmplitudeNode(name, child=v, parents=[], amplitudes=np.asarray(amps))


def _cond(name, parent_var, table):
    v = QVar(name, dim=table.shape[0])
    return AmplitudeNode(name, child=v, parents=[parent_var],
                         amplitudes=np.asarray(table, dtype=np.complex128))


def test_add_node_registers_vars_and_edges():
    a = _root("A")
    b = _cond("B", a.child, np.eye(2))
    qbn = QuantumBeliefNet([a, b])
    assert [v.name for v in qbn.variables] == ["A", "B"]
    assert qbn.get_node("B").parents == [a.child]


def test_add_node_rejects_duplicate_child():
    qbn = QuantumBeliefNet([_root("A")])
    with pytest.raises(ValueError, match="already has a defining node"):
        qbn.add_node(_root("A"))


def test_add_node_rejects_dim_mismatch():
    a = _root("A", dim=2)
    bad = AmplitudeNode("B", child=QVar("B", dim=2), parents=[QVar("A", dim=3)],
                        amplitudes=np.eye(2, 3), validate=False)
    with pytest.raises(ValueError, match="Dimension mismatch"):
        QuantumBeliefNet([a, bad])


def test_add_node_detects_cycle_and_rolls_back():
    a = QVar("A", dim=2)
    b = QVar("B", dim=2)
    eye = np.eye(2, dtype=np.complex128)
    node_a = AmplitudeNode("nA", child=a, parents=[b], amplitudes=eye)
    qbn = QuantumBeliefNet([node_a])  # A | B alone: no cycle (B rootless)
    node_b = AmplitudeNode("nB", child=b, parents=[a], amplitudes=eye)
    with pytest.raises(ValueError, match="directed cycle"):
        qbn.add_node(node_b)
    # Rollback: B must not be left wired as a node
    assert "B" not in qbn._nodes
    assert "B" not in qbn._children.get("A", [])


def test_do_intervention_replaces_node_with_root():
    a = _root("A")
    b = _cond("B", a.child, np.array([[0.0, 1.0], [1.0, 0.0]]))  # B = NOT A
    qbn = QuantumBeliefNet([a, b])

    ket_0 = np.array([1.0, 0.0], dtype=np.complex128)
    intervened = qbn.do({"A": ket_0})

    do_node = intervened.get_node("A")
    assert do_node.parents == []
    np.testing.assert_allclose(do_node.data, ket_0)
    # B still depends on A
    assert intervened.get_node("B").parents == [a.child]
    # original net untouched
    assert qbn.get_node("A").name == "A"
    assert len(qbn.nodes) == 2


def test_do_rejects_unnormalized_state():
    a = _root("A")
    qbn = QuantumBeliefNet([a])
    with pytest.raises(ValueError, match="failed normalization"):
        qbn.do({"A": np.array([1.0, 1.0], dtype=np.complex128)})
