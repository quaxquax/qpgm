"""Rhyme (RhymeQ) backend tests.

The real Rhyme beta SDK ships a Linux/x86-64 binary only, so on platforms
where it cannot be imported we fall back to `tests.mock_rhyme`, a local
simulator implementing the documented branch-amplitude semantics. On a
Linux machine (e.g. a Rhyme Codespace) the real SDK is used instead and
these same tests exercise it end to end.
"""

import sys

import numpy as np
import pytest

try:
    import rhyme  # noqa: F401  (real SDK, Linux/Codespace)
    USING_MOCK = False
except ImportError:
    from tests import mock_rhyme
    sys.modules["rhyme"] = mock_rhyme
    USING_MOCK = True

from qpgm.core.nodes import AmplitudeNode
from qpgm.core.variables import QVar
from qpgm.graphs.dag import QuantumBeliefNet
from qpgm.inference.exact import query_posterior
from qpgm.inference.rhyme_compiler import RhymeCompiler

from tests.test_compiler import (
    _build_monty_hall_qbn,
    _build_young_double_slit_qbn,
)


@pytest.fixture(autouse=True)
def _seed_mock():
    if USING_MOCK:
        mock_rhyme.seed(1234)


def _estimate_marginal_from_shots(
    sampler,
    query_var: str,
    dim: int,
    shots: int = 10_000,
) -> tuple[np.ndarray, float]:
    """Run a compiled sampler; returns
    (posterior_marginal_probs over accepted shots, acceptance_rate).

    Post-selection (classical evidence, uncomputed superposition evidence,
    and quantum-eraser checks on coherent latents) is applied inside
    `sampler.run`; the acceptance rate is the postselection probability
    (P(evidence) when no coherent latents are erased).
    """
    accepted = sampler.run(shots=shots)
    if not accepted:
        raise RuntimeError("Zero accepted shots.")

    counts = np.zeros(dim, dtype=np.float64)
    for sample in accepted:
        counts[sample[query_var]] += 1.0
    return counts / len(accepted), sampler.acceptance_rate


# =====================================================================
# 1. Classical Monty Hall
# =====================================================================

def test_rhyme_monty_hall_decohered_posterior():
    """Monty Hall with evidence M=2: P(Prize | M=2) = [1/3, 2/3, 0],
    P(M=2) = 1/2."""
    qbn = _build_monty_hall_qbn()
    sampler = RhymeCompiler.compile_qbn(qbn, ["P", "M"], evidence={"M": 2})
    assert sampler.postselect == {"M": 2}

    post_probs, prob_m2 = _estimate_marginal_from_shots(
        sampler, "P", 3, shots=8_000)

    assert prob_m2 == pytest.approx(0.5, abs=0.02)
    np.testing.assert_allclose(post_probs, [1/3, 2/3, 0.0], atol=0.02)


# =====================================================================
# 2. Young double slit: coherence vs decoherence
# =====================================================================

def test_rhyme_double_slit_coherent_interference_cancels_spot():
    """Root/NL/NR kept coherent (unmeasured): the -0.1 and +0.1 path
    amplitudes cancel exactly, P(spot=0) = 0."""
    qbn = _build_young_double_slit_qbn()
    sampler = RhymeCompiler.compile_qbn(
        qbn, ["Screen"], coherent_vars=["Root", "NL", "NR"])

    screen_probs, _ = _estimate_marginal_from_shots(
        sampler, "Screen", 2, shots=4_000)
    np.testing.assert_allclose(screen_probs, [0.0, 1.0], atol=1e-6)


def test_rhyme_double_slit_latent_decoherence_restores_spot():
    """With coherent_vars empty the latents are measured mid-program;
    which-path decoherence restores P(spot=0) = |0.1|^2 = 0.01."""
    qbn = _build_young_double_slit_qbn()
    sampler = RhymeCompiler.compile_qbn(qbn, ["Screen"], coherent_vars=[])

    screen_probs, _ = _estimate_marginal_from_shots(
        sampler, "Screen", 2, shots=10_000)
    np.testing.assert_allclose(screen_probs, [0.01, 0.99], atol=0.005)


# =====================================================================
# 3. Causal do() intervention
# =====================================================================

def test_rhyme_causal_do_intervention_severs_parents():
    """do(M=0) severs Monty from Prize: P(M=0) = 1 and P stays uniform."""
    qbn = _build_monty_hall_qbn()
    ket_0 = np.array([1.0, 0.0, 0.0], dtype=np.complex128)

    sampler = RhymeCompiler.compile_qbn(
        qbn.do({"M": ket_0}), ["P", "M"], evidence={"M": 0})

    post_probs, prob_m0 = _estimate_marginal_from_shots(
        sampler, "P", 3, shots=8_000)

    assert prob_m0 == pytest.approx(1.0, abs=1e-9)
    np.testing.assert_allclose(post_probs, [1/3, 1/3, 1/3], atol=0.02)


# =====================================================================
# 4. Superposition (state-vector) evidence
# =====================================================================

def test_rhyme_superposition_evidence_conditioning():
    """Conditioning on Slit = |-> with a |+> prior.

    The joint state is (|0>|+> + |1>|->)/sqrt(2) (Screen applies H to Slit).
    Projecting Slit onto <-| leaves Screen in (|+> - |->)/2 = |1>/sqrt(2)
    with P(evidence) = 1/2. The compiler rotates |-> to |0> (uncompute) and
    post-selects on Slit == 0.
    """
    slit = QVar("Slit", dim=2)
    screen = QVar("Screen", dim=2)
    s = 1.0 / np.sqrt(2.0)
    h_gate = np.array([[s, s], [s, -s]], dtype=np.complex128)

    qbn = QuantumBeliefNet([
        AmplitudeNode("Slit", child=slit, parents=[],
                      amplitudes=np.array([s, s], dtype=np.complex128)),
        AmplitudeNode("Screen", child=screen, parents=[slit],
                      amplitudes=h_gate),
    ])
    ket_minus = np.array([s, -s], dtype=np.complex128)

    sampler = RhymeCompiler.compile_qbn(
        qbn, ["Screen"], evidence={"Slit": ket_minus})
    assert sampler.postselect == {"Slit": 0}

    probs, p_ev = _estimate_marginal_from_shots(
        sampler, "Screen", 2, shots=12_000)

    assert p_ev == pytest.approx(0.5, abs=0.02)
    np.testing.assert_allclose(probs, [0.0, 1.0], atol=0.02)


# =====================================================================
# 5. Non-uniform / complex-phase & non-power-of-2 coherent latents
# =====================================================================

def test_rhyme_nonuniform_complex_latent_matches_quimb():
    """Coherent latent A with non-uniform magnitudes AND complex phase.

    Regression test: inverse-preparation erasure (U†) weights branches by
    |psi(a)|^2 and drops the phase (~[0.927, 0.073]), whereas Hadamard
    projection reproduces the exact Feynman/Tucci sum ([0.74, 0.26]).
    """
    a = QVar("A", dim=2)
    b = QVar("B", dim=2)
    s = 1.0 / np.sqrt(2.0)

    qbn = QuantumBeliefNet([
        AmplitudeNode(
            "A",
            child=a,
            parents=[],
            amplitudes=np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=np.complex128),
        ),
        AmplitudeNode(
            "B",
            child=b,
            parents=[a],
            amplitudes=np.array([[s, s], [s, -s]], dtype=np.complex128),
        ),
    ])

    rho_exact, _ = query_posterior(qbn, ["B"], coherent_vars=["A"])
    exact_probs = np.real(np.diag(rho_exact))
    np.testing.assert_allclose(exact_probs, [0.74, 0.26], atol=1e-9)

    sampler = RhymeCompiler.compile_qbn(qbn, ["B"], coherent_vars=["A"])
    got_probs, _ = _estimate_marginal_from_shots(sampler, "B", 2, shots=12_000)
    np.testing.assert_allclose(got_probs, exact_probs, atol=0.025)


def test_rhyme_non_power_of_two_coherent_latent_matches_quimb():
    """3-state coherent latent (bit_width=2) with complex amplitudes.

    Verifies that padding basis state 3 stays at amplitude 0 and does not
    leak into the Hadamard projection onto state 0.
    """
    a = QVar("A", dim=3)
    b = QVar("B", dim=2)
    s = 1.0 / np.sqrt(2.0)

    prior = np.array([0.5, 0.5j, np.sqrt(0.5)], dtype=np.complex128)
    cond = np.array(
        [
            [s, s * 1j, np.sqrt(0.25)],
            [s, s, np.sqrt(0.75) * np.exp(1j * np.pi / 4)],
        ],
        dtype=np.complex128,
    )
    qbn = QuantumBeliefNet([
        AmplitudeNode("A", child=a, parents=[], amplitudes=prior),
        AmplitudeNode("B", child=b, parents=[a], amplitudes=cond),
    ])

    rho_exact, _ = query_posterior(qbn, ["B"], coherent_vars=["A"])
    exact_probs = np.real(np.diag(rho_exact))

    sampler = RhymeCompiler.compile_qbn(qbn, ["B"], coherent_vars=["A"])
    got_probs, _ = _estimate_marginal_from_shots(sampler, "B", 2, shots=16_000)
    np.testing.assert_allclose(got_probs, exact_probs, atol=0.025)
