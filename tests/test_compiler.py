"""Phase 3 unit tests: QuimbCompiler coherent/decohered compilation.

Includes the architecture.md benchmark networks (classical Monty Hall and
the quantum Young double slit) at compiler level.
"""

import numpy as np
import pytest

from qpgm.core.nodes import AmplitudeNode
from qpgm.core.variables import QVar
from qpgm.graphs.dag import QuantumBeliefNet
from qpgm.inference.compiler import QuimbCompiler


# ---------------------------------------------------------------------
# Benchmark network builders (mirrors architecture.md section 9)
# ---------------------------------------------------------------------

def _build_monty_hall_qbn() -> QuantumBeliefNet:
    P = QVar("P", dim=3)
    C = QVar("C", dim=3)
    M = QVar("M", dim=3)

    node_P = AmplitudeNode.from_probabilities(
        "Prize", child=P, parents=[], cpt=np.full(3, 1.0 / 3.0))
    node_C = AmplitudeNode.from_probabilities(
        "Choice", child=C, parents=[], cpt=np.array([1.0, 0.0, 0.0]))

    prob_M = np.zeros((3, 3, 3))
    for p in range(3):
        for c in range(3):
            valid_doors = [m for m in range(3) if m != p and m != c]
            for m in valid_doors:
                prob_M[m, p, c] = 1.0 / len(valid_doors)
    node_M = AmplitudeNode.from_probabilities(
        "Monty", child=M, parents=[P, C], cpt=prob_M)
    return QuantumBeliefNet([node_P, node_C, node_M])


def _build_young_double_slit_qbn() -> QuantumBeliefNet:
    root = QVar("Root", dim=2)
    nl = QVar("NL", dim=2)
    nr = QVar("NR", dim=2)
    screen = QVar("Screen", dim=2)

    s = 1.0 / np.sqrt(2.0)
    node_root = AmplitudeNode("Root", child=root, parents=[],
                              amplitudes=np.array([s, s], dtype=np.complex128))
    node_nl = AmplitudeNode("NL", child=nl, parents=[root],
            amplitudes=np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128))
    node_nr = AmplitudeNode("NR", child=nr, parents=[root],
            amplitudes=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128))

    amp_screen = np.zeros((2, 2, 2), dtype=np.complex128)
    amp_screen[0, 1, 0] = -0.1
    amp_screen[1, 1, 0] = 0.0100546310011561 + 0.9949366333568337j
    amp_screen[0, 0, 1] = 0.1
    amp_screen[1, 0, 1] = 0.99498743710661995
    amp_screen[1, 1, 1] = 1.0  # dummy row, unreachable (1,1)
    node_screen = AmplitudeNode("Screen", child=screen, parents=[nl, nr],
                                amplitudes=amp_screen,
                                allow_impossible_parents=True)
    return QuantumBeliefNet([node_root, node_nl, node_nr, node_screen])


def _query_probs(tn, ket_ind: str, bra_ind: str) -> np.ndarray:
    """Contract and normalize a single-query-var density matrix -> probs."""
    rho = tn.contract(output_inds=[ket_ind, bra_ind], optimize="auto-hq")
    rho = rho.to_dense([ket_ind], [bra_ind])
    rho = rho / np.trace(rho)
    return np.real(np.diag(rho))


# ---------------------------------------------------------------------
# Coherent compilation
# ---------------------------------------------------------------------

def test_coherent_tn_full_amplitude_monty_hall():
    """Single amplitude: psi(P=0, C=0, M=1) = sqrt(1/3) * 1 * sqrt(1/2)."""
    qbn = _build_monty_hall_qbn()
    ket = lambda i: np.eye(3, dtype=np.complex128)[i]
    tn = QuimbCompiler.to_coherent_tn(
        qbn, evidence={"P": ket(0), "C": ket(0), "M": ket(1)})
    amp = tn.contract(output_inds=())
    expected = np.sqrt(1.0 / 3.0) * np.sqrt(0.5)
    assert np.abs(amp) ** 2 == pytest.approx(expected ** 2, rel=1e-9)


def test_coherent_tn_open_vars_return_amplitude_tensor():
    """With no evidence, contraction yields the joint amplitude tensor."""
    qbn = _build_young_double_slit_qbn()
    tn = QuimbCompiler.to_coherent_tn(qbn)
    psi = tn.contract(output_inds=["Root", "NL", "NR", "Screen"])
    assert set(psi.inds) == {"Root", "NL", "NR", "Screen"}
    # spot amplitudes per path: Root=0 -> (NL=1, NR=0) with amp s*(-0.1);
    # Root=1 -> (NL=0, NR=1) with amp s*(+0.1)
    val = psi.to_dense(["Root"], ["NL"], ["NR"], ["Screen"])
    s = 1.0 / np.sqrt(2.0)
    assert val[0, 1, 0, 0] == pytest.approx(s * -0.1)
    assert val[1, 0, 1, 0] == pytest.approx(s * 0.1)


# ---------------------------------------------------------------------
# Decohered compilation: classical Monty Hall
# ---------------------------------------------------------------------

def test_classical_monty_hall_decohered_posterior():
    """Monty opens door 2 -> posterior (1/3, 2/3, 0), P(M=2) = 1/2."""
    qbn = _build_monty_hall_qbn()
    obs_M2 = np.array([0.0, 0.0, 1.0], dtype=np.complex128)
    tn = QuimbCompiler.to_decohered_tn(
        qbn, query_vars=["P"], evidence={"M": obs_M2})

    rho = tn.contract(output_inds=["P_ket", "P_bra"], optimize="auto-hq")
    rho = rho.to_dense(["P_ket"], ["P_bra"])
    prob_M2 = np.real(np.trace(rho))
    rho = rho / prob_M2

    assert prob_M2 == pytest.approx(0.5, abs=1e-9)
    np.testing.assert_allclose(np.real(np.diag(rho)),
                               [1.0 / 3.0, 2.0 / 3.0, 0.0], atol=1e-9)


def test_causal_do_intervention_severs_parents():
    """do(M = |0>) leaves P uniform [1/3, 1/3, 1/3]."""
    qbn = _build_monty_hall_qbn()
    ket_0 = np.array([1.0, 0.0, 0.0], dtype=np.complex128)

    intervened_qbn = qbn.do({"M": ket_0})
    tn = QuimbCompiler.to_decohered_tn(intervened_qbn, query_vars=["P"])
    np.testing.assert_allclose(
        _query_probs(tn, "P_ket", "P_bra"), [1.0 / 3.0] * 3, atol=1e-9)


# ---------------------------------------------------------------------
# Decohered compilation: quantum Young double slit
# ---------------------------------------------------------------------

def test_double_slit_coherent_interference_cancels_spot():
    """Root, NL, NR kept coherent -> exact destructive interference."""
    qbn = _build_young_double_slit_qbn()
    tn = QuimbCompiler.to_decohered_tn(
        qbn, query_vars=["Screen"], coherent_vars=["Root", "NL", "NR"])
    np.testing.assert_allclose(
        _query_probs(tn, "Screen_ket", "Screen_bra"), [0.0, 1.0], atol=1e-9)


def test_double_slit_which_path_evidence_restores_spot():
    """Observing the path (NL=1) decoheres: P(spot) = |0.1|^2 = 0.01."""
    qbn = _build_young_double_slit_qbn()
    ket_1 = np.array([0.0, 1.0], dtype=np.complex128)
    tn = QuimbCompiler.to_decohered_tn(
        qbn, query_vars=["Screen"], evidence={"NL": ket_1})
    np.testing.assert_allclose(
        _query_probs(tn, "Screen_ket", "Screen_bra"), [0.01, 0.99], atol=1e-9)


def test_double_slit_latent_decoherence_restores_spot():
    """Default latent tracing of Root/NL/NR destroys interference."""
    qbn = _build_young_double_slit_qbn()
    tn = QuimbCompiler.to_decohered_tn(qbn, query_vars=["Screen"])
    np.testing.assert_allclose(
        _query_probs(tn, "Screen_ket", "Screen_bra"), [0.01, 0.99], atol=1e-9)


def test_compiler_rejects_unknown_var_names():
    qbn = _build_monty_hall_qbn()
    with pytest.raises(ValueError, match="not in model"):
        QuimbCompiler.to_decohered_tn(qbn, query_vars=["ZZZ"])
    with pytest.raises(ValueError, match="not in model"):
        QuimbCompiler.to_decohered_tn(qbn, coherent_vars=["ZZZ"])
    with pytest.raises(ValueError, match="not in model"):
        QuimbCompiler.to_decohered_tn(
            qbn, evidence={"ZZZ": np.array([1.0, 0.0, 0.0])})
