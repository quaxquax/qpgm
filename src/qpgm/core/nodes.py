"""Node types: AmplitudeNode (QB-Net) & QuantumMarkovNode (QMC/QHMM)."""

from autoray import numpy as anp  # lazy numpy-namespace dispatcher (backend agnostic)
import quimb.tensor as qtn
from numpy.typing import ArrayLike

from qpgm.core.validation import check_cptp, check_isometry
from qpgm.core.variables import QVar


class AmplitudeNode:
    """A complex Conditional Amplitude Table A(X | Pa(X)) generalizing
    classical CPTs (Robert Tucci's QB-Net formalism).

    Tensor index order: (child, parent_1, parent_2, ...)

    Invariant (isometry): for every parent configuration pa,
        sum_x |A(x | pa)|^2 == 1.
    Legacy quantum-fog networks (e.g. YoungDoubleSlit.bif) use zero rows for
    parent configurations that can never occur; strict validation rejects
    these, pass allow_impossible_parents=True to permit them (with a
    UserWarning).
    """

    def __init__(
        self,
        name: str,
        child: QVar,
        parents: list[QVar],
        amplitudes: ArrayLike,
        validate: bool = True,
        allow_impossible_parents: bool = False,
    ):
        self.name = name
        self.child = child
        self.parents = parents
        self.all_vars = [child] + list(parents)
        self.data = amplitudes
        self.allow_impossible_parents = allow_impossible_parents

        expected_shape = tuple(v.dim for v in self.all_vars)
        if self.data.shape != expected_shape:
            raise ValueError(f"Expected shape {expected_shape}, got {self.data.shape}")

        if validate:
            self.validate_isometry()

    @classmethod
    def from_probabilities(cls, name, child, parents, cpt: ArrayLike, **kw):
        """Builds a classical node: real non-negative amplitudes A = sqrt(P)."""
        return cls(name, child, parents, amplitudes=anp.sqrt(cpt), **kw)

    def validate_isometry(self, atol: float = 1e-6):
        """Verifies sum_{child} |A(child | parents)|^2 == 1 for all parent configs."""
        check_isometry(self.data, self.name, atol=atol,
                       allow_impossible_parents=self.allow_impossible_parents)


class QuantumMarkovNode:
    """A single discrete time step with a latent quantum memory register,
    a Kraus environment channel, and an optional visible emission.

    Tensor index order: (emission_y, kraus_k, mem_in, mem_out), shape
    (d, r, chi_in, chi_out).
      * r = 1: pure coherent evolution (MPS site tensor).
      * r > 1: noisy / open quantum evolution (MPDO / Kraus channel).
      * d = 1: unobserved latent step.

    Invariant (CPTP completeness):
        sum_{y, k} K_{y,k}^dagger K_{y,k} == I_{chi_in}.
    """

    def __init__(
        self,
        name: str,
        mem_in: QVar,
        mem_out: QVar,
        emission: QVar | None = None,
        kraus_ops: ArrayLike = None,
        validate: bool = True,
    ):
        self.name = name
        self.mem_in = mem_in
        self.mem_out = mem_out
        self.emission = emission or QVar(f"{name}_null_emit", dim=1)
        self.data = self._canonicalize_shape(kraus_ops)
        self.kraus_var = QVar(f"{name}_kraus", dim=self.data.shape[1])

        expected_mem = (self.emission.dim, self.data.shape[1],
                        self.mem_in.dim, self.mem_out.dim)
        if self.data.shape != expected_mem:
            raise ValueError(
                f"Expected shape {expected_mem} (emission, kraus, mem_in, mem_out), "
                f"got {self.data.shape}")

        if validate:
            self.validate_cptp()

    def _canonicalize_shape(self, arr):
        if len(arr.shape) == 3:
            return anp.reshape(arr, (arr.shape[0], 1, arr.shape[1], arr.shape[2]))
        if len(arr.shape) == 4:
            return arr
        raise ValueError(
            f"Expected 3D (d, chi_in, chi_out) or 4D (d, r, chi_in, chi_out), "
            f"got {arr.shape}")

    def validate_cptp(self, atol: float = 1e-6):
        """Verifies sum_{y, k} K_{y,k}^dagger K_{y,k} == I_{chi_in}."""
        check_cptp(self.data, self.mem_in.dim, self.name, atol=atol)

    def to_quimb_tensors(self, observed_y: int | None = None) -> list[qtn.Tensor]:
        """Compiles into double-sided ket/bra tensors with automatic Kraus
        environment tracing."""
        ket_inds = [self.emission.name, self.kraus_var.name,
                    f"{self.mem_in.name}_ket", f"{self.mem_out.name}_ket"]
        bra_inds = [f"{self.emission.name}_bra", self.kraus_var.name,
                    f"{self.mem_in.name}_bra", f"{self.mem_out.name}_bra"]

        t_ket = qtn.Tensor(data=self.data, inds=ket_inds, tags={self.name, "KET"})
        t_bra = qtn.Tensor(data=anp.conj(self.data), inds=bra_inds, tags={self.name, "BRA"})
        tensors = [t_ket, t_bra]

        if observed_y is not None:
            proj = self._basis_vector(self.emission.dim, observed_y)
            tensors.append(qtn.Tensor(data=proj, inds=[self.emission.name],
                                      tags={self.name, "OBS"}))
            tensors.append(qtn.Tensor(data=proj, inds=[f"{self.emission.name}_bra"],
                                      tags={self.name, "OBS"}))
        else:
            # Trace out unobserved emission
            t_bra.reindex_({f"{self.emission.name}_bra": self.emission.name})

        return tensors

    def _basis_vector(self, dim: int, idx: int):
        import numpy as np
        vec = np.zeros(dim, dtype=self.data.dtype)
        vec[idx] = 1.0
        return anp.asarray(vec, like=self.data)
