"""Phase 1 unit tests: QVar, AmplitudeNode, QuantumMarkovNode validation."""

import numpy as np
import pytest

from qpgm.core.nodes import AmplitudeNode, QuantumMarkovNode
from qpgm.core.variables import QVar


# ---------------------------------------------------------------------
# QVar
# ---------------------------------------------------------------------

def test_qvar_rejects_zero_dimension():
    with pytest.raises(ValueError, match="dimension must be >= 1"):
        QVar("X", dim=0)


def test_qvar_is_immutable_and_hashable():
    x = QVar("X", dim=2)
    assert hash(x) == hash(QVar("X", dim=2))
    with pytest.raises(AttributeError):
        x.dim = 3


# ---------------------------------------------------------------------
# AmplitudeNode validation
# ---------------------------------------------------------------------

def test_amplitude_node_rejects_unnormalized_columns():
    x = QVar("X", dim=2)
    # Sum of squared magnitudes = 0.5^2 + 0.5^2 = 0.5 != 1.0
    bad_amps = np.array([0.5, 0.5], dtype=np.complex128)
    with pytest.raises(ValueError, match="failed normalization"):
        AmplitudeNode(name="bad_x", child=x, parents=[], amplitudes=bad_amps)


def test_amplitude_node_accepts_valid_isometry():
    x = QVar("X", dim=2)
    p = QVar("P", dim=2)
    amps = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    node = AmplitudeNode(name="id", child=x, parents=[p], amplitudes=amps)
    assert node.all_vars == [x, p]


def test_amplitude_node_rejects_wrong_shape():
    x = QVar("X", dim=2)
    p = QVar("P", dim=3)
    amps = np.eye(2, dtype=np.complex128)
    with pytest.raises(ValueError, match="Expected shape"):
        AmplitudeNode(name="bad_shape", child=x, parents=[p], amplitudes=amps)


def test_amplitude_node_from_probabilities():
    x = QVar("X", dim=3)
    cpt = np.array([0.2, 0.3, 0.5])
    node = AmplitudeNode.from_probabilities("prior", child=x, parents=[], cpt=cpt)
    np.testing.assert_allclose(np.abs(node.data) ** 2, cpt, atol=1e-12)
    np.testing.assert_allclose(node.data, np.sqrt(cpt), atol=1e-12)


def test_amplitude_node_impossible_parents_flag():
    """A zero-norm parent configuration (legacy q-fog 'zero row') must be
    rejected by strict validation, but accepted with a UserWarning when
    allow_impossible_parents=True. Partially-subnormalized rows still fail.
    """
    x = QVar("X", dim=2)
    p = QVar("P", dim=2)
    amps = np.zeros((2, 2), dtype=np.complex128)
    amps[0, 1] = 1.0  # parent config P=1 fine; P=0 is an impossible zero row

    with pytest.raises(ValueError, match="failed normalization"):
        AmplitudeNode("strict", child=x, parents=[p], amplitudes=amps)

    with pytest.warns(UserWarning, match="unreachable"):
        AmplitudeNode("lenient", child=x, parents=[p], amplitudes=amps,
                      allow_impossible_parents=True)

    half = amps.copy()
    half[0, 0] = 0.5  # partially subnormalized: still an error even with the flag
    with pytest.raises(ValueError, match="failed normalization"):
        AmplitudeNode("partial", child=x, parents=[p], amplitudes=half,
                      allow_impossible_parents=True)


# ---------------------------------------------------------------------
# QuantumMarkovNode validation
# ---------------------------------------------------------------------

def test_markov_node_rejects_non_cptp_channel():
    m0 = QVar("M0", dim=2)
    m1 = QVar("M1", dim=2)
    y0 = QVar("Y0", dim=2)
    # Zero tensor violates sum_{y,k} K^dag K = I
    bad_kraus = np.zeros((2, 1, 2, 2), dtype=np.complex128)
    with pytest.raises(ValueError, match="violates CPTP completeness"):
        QuantumMarkovNode(name="bad_step", mem_in=m0, mem_out=m1,
                          emission=y0, kraus_ops=bad_kraus)


def test_markov_node_rejects_unnormalized_instrument():
    m0 = QVar("M0", dim=2)
    m1 = QVar("M1", dim=2)
    y0 = QVar("Y0", dim=2)
    # K[0]=I, K[1]=X gives sum_y K^dag K = 2I, not I
    K = np.zeros((2, 1, 2, 2), dtype=np.complex128)
    K[0, 0] = np.eye(2)
    K[1, 0] = np.array([[0.0, 1.0], [1.0, 0.0]])
    with pytest.raises(ValueError, match="violates CPTP completeness"):
        QuantumMarkovNode(name="not_cptp", mem_in=m0, mem_out=m1,
                          emission=y0, kraus_ops=K)


def test_markov_node_accepts_bitflip_channel():
    m0 = QVar("M0", dim=2)
    m1 = QVar("M1", dim=2)
    p = 0.3
    X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    K = np.zeros((1, 2, 2, 2), dtype=np.complex128)  # d=1 latent step, r=2
    K[0, 0] = np.sqrt(1.0 - p) * np.eye(2)
    K[0, 1] = np.sqrt(p) * X
    node = QuantumMarkovNode(name="bitflip", mem_in=m0, mem_out=m1, kraus_ops=K)
    assert node.emission.dim == 1  # default null emission
    assert node.kraus_var.dim == 2


def _projective_instrument_3d() -> np.ndarray:
    """CPTP-valid 3D Kraus tensor: projective measurement K[y] = |y><y|."""
    arr = np.zeros((2, 2, 2), dtype=np.complex128)
    arr[0] = np.diag([1.0, 0.0])
    arr[1] = np.diag([0.0, 1.0])
    return arr


def test_markov_node_canonicalizes_3d_to_4d():
    m0 = QVar("M0", dim=2)
    m1 = QVar("M1", dim=2)
    y0 = QVar("Y0", dim=2)
    node = QuantumMarkovNode(name="pure", mem_in=m0, mem_out=m1,
                             emission=y0, kraus_ops=_projective_instrument_3d())
    assert node.data.shape == (2, 1, 2, 2)
    assert node.kraus_var.dim == 1


def test_markov_node_rejects_bad_rank():
    m0 = QVar("M0", dim=2)
    m1 = QVar("M1", dim=2)
    with pytest.raises(ValueError, match="Expected 3D"):
        QuantumMarkovNode(name="bad_rank", mem_in=m0, mem_out=m1,
                          kraus_ops=np.eye(2))


def test_markov_node_rejects_mem_dim_mismatch():
    m0 = QVar("M0", dim=2)
    m1 = QVar("M1", dim=3)  # but array is 2x2
    K = np.eye(2, dtype=np.complex128).reshape(1, 1, 2, 2)
    with pytest.raises(ValueError, match="Expected shape"):
        QuantumMarkovNode(name="dim_mismatch", mem_in=m0, mem_out=m1, kraus_ops=K)


def test_markov_node_to_quimb_tensors_shapes():
    m0 = QVar("M0", dim=2)
    m1 = QVar("M1", dim=2)
    y0 = QVar("Y0", dim=2)
    node = QuantumMarkovNode(name="pure", mem_in=m0, mem_out=m1,
                             emission=y0, kraus_ops=_projective_instrument_3d())

    # Unobserved emission: ket + bra, bra emission reindexed onto ket's wire
    tensors = node.to_quimb_tensors()
    assert len(tensors) == 2
    ket, bra = tensors
    assert ket.inds == ("Y0", "pure_kraus", "M0_ket", "M1_ket")
    assert bra.inds == ("Y0", "pure_kraus", "M0_bra", "M1_bra")

    # Observed emission y=1: adds two projector tensors
    tensors_obs = node.to_quimb_tensors(observed_y=1)
    assert len(tensors_obs) == 4
    obs_ket, obs_bra = tensors_obs[2], tensors_obs[3]
    assert obs_ket.inds == ("Y0",)
    assert obs_bra.inds == ("Y0_bra",)
    np.testing.assert_allclose(obs_ket.data, [0.0, 1.0])
