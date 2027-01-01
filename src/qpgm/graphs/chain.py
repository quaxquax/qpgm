"""QuantumMarkovChain: sequential 1D quantum chains (MPS/MPDO topologies).

Provides O(T * chi^3) left-to-right boundary contraction and
stationary-state / spectral-gap analysis for time-homogeneous chains.
"""

import numpy as np
from autoray import numpy as anp
import quimb.tensor as qtn
from numpy.typing import ArrayLike
from scipy.sparse.linalg import LinearOperator, eigs

from qpgm.core.nodes import QuantumMarkovNode
from qpgm.core.variables import QVar


class QuantumMarkovChain:
    """
    Sequential Quantum Markov Chain / Quantum Hidden Markov Model (QHMM).
    Evolves an initial latent density matrix rho_0 through a sequence of
    QuantumMarkovNode steps.
    """

    def __init__(
        self,
        init_var: QVar,
        init_rho: ArrayLike,
        steps: list[QuantumMarkovNode] | None = None,
        validate: bool = True,
    ):
        self.init_var = init_var
        self.init_rho = np.asarray(init_rho)
        self.steps: list[QuantumMarkovNode] = []

        if validate:
            self._validate_init_rho()

        if steps:
            for step in steps:
                self.add_step(step)

    def _validate_init_rho(self, atol: float = 1e-6) -> None:
        expected = (self.init_var.dim, self.init_var.dim)
        if self.init_rho.shape != expected:
            raise ValueError(
                f"Expected init_rho shape {expected}, got {self.init_rho.shape}")
        trace = anp.trace(self.init_rho)
        if abs(float(anp.real(trace)) - 1.0) > atol:
            raise ValueError(f"Initial density matrix must have trace 1, got {trace}")

    def add_step(self, step: QuantumMarkovNode) -> None:
        expected_in = self.steps[-1].mem_out if self.steps else self.init_var
        if step.mem_in != expected_in:
            raise ValueError(
                f"Step '{step.name}' expects incoming memory '{step.mem_in.name}' "
                f"(dim={step.mem_in.dim}), but previous register is "
                f"'{expected_in.name}' (dim={expected_in.dim})."
            )
        self.steps.append(step)

    def to_quimb_tn(self, observations: dict[int, int] | None = None
                    ) -> qtn.TensorNetwork:
        """
        Compiles the full chain into a double-sided quimb TensorNetwork.
        `observations` maps step index t -> observed classical emission y_t.
        """
        observations = observations or {}
        tensors = [
            qtn.Tensor(
                data=self.init_rho,
                inds=[f"{self.init_var.name}_ket", f"{self.init_var.name}_bra"],
                tags={"INIT_RHO"},
            )
        ]

        for t, step in enumerate(self.steps):
            obs_y = observations.get(t, None)
            tensors.extend(step.to_quimb_tensors(observed_y=obs_y))

        return qtn.TensorNetwork(tensors)

    def final_mem_inds(self) -> tuple[str, str]:
        """Open ket/bra indices of the final memory register."""
        last = self.steps[-1].mem_out if self.steps else self.init_var
        return f"{last.name}_ket", f"{last.name}_bra"

    def forward_sweep(
        self, observations: dict[int, int] | None = None
    ) -> tuple[ArrayLike, float]:
        """
        Exact O(T * d * r * chi^3) left-to-right boundary contraction.
        Returns:
            (rho_final_normalized, likelihood_of_observations)
        """
        observations = observations or {}
        rho = self.init_rho  # shape: (chi_0_ket, chi_0_bra)

        for t, step in enumerate(self.steps):
            K = step.data  # shape: (d, r, chi_in, chi_out)
            obs_y = observations.get(t, None)

            if obs_y is not None:
                # Slice emission index y = obs_y -> shape: (r, chi_in, chi_out)
                K_y = K[obs_y]
                # rho'_{c,d} = sum_{a,b,k} rho_{a,b} K_{k,a,c} conj(K)_{k,b,d}
                rho = anp.einsum("ab,kac,kbd->cd", rho, K_y, anp.conj(K_y))
            else:
                # Marginalize over all emissions y and Kraus operators k
                rho = anp.einsum("ab,ykac,ykbd->cd", rho, K, anp.conj(K))

        prob_obs = float(anp.real(anp.trace(rho)))
        rho_norm = rho / prob_obs if prob_obs > 0 else rho
        return rho_norm, prob_obs

    @staticmethod
    def stationary_analysis(
        kernel_node: QuantumMarkovNode, num_eigenvalues: int = 2
    ) -> tuple[np.ndarray, float]:
        """
        For a time-homogeneous channel (mem_in.dim == mem_out.dim == chi),
        computes the steady-state density matrix rho_inf and spectral gap
        Delta = 1 - |lambda_2| using a matrix-free transfer operator.
        """
        chi = kernel_node.mem_in.dim
        if kernel_node.mem_out.dim != chi:
            raise ValueError("Stationary analysis requires mem_in.dim == mem_out.dim.")

        K = np.asarray(kernel_node.data)  # (d, r, chi, chi)

        def transfer_matvec(vec: np.ndarray) -> np.ndarray:
            rho = vec.reshape((chi, chi))
            rho_next = np.einsum("ab,ykac,ykbd->cd", rho, K, np.conj(K))
            return rho_next.reshape(-1)

        dim_op = chi * chi
        if num_eigenvalues + 2 >= dim_op:
            # Dense fallback: scipy eigs requires k < N - 1, which tiny
            # channels violate; below this size dense is faster anyway.
            mat = np.zeros((dim_op, dim_op), dtype=K.dtype)
            for j in range(dim_op):
                col = np.zeros(dim_op, dtype=K.dtype)
                col[j] = 1.0
                mat[:, j] = transfer_matvec(col)
            evals, evecs = np.linalg.eig(mat)
        else:
            op = LinearOperator(shape=(dim_op, dim_op),
                                matvec=transfer_matvec, dtype=K.dtype)
            evals, evecs = eigs(op, k=num_eigenvalues, which="LM")

        # Sort eigenvalues by descending magnitude
        order = np.argsort(-np.abs(evals))
        evals = evals[order]
        evecs = evecs[:, order]

        rho_inf = evecs[:, 0].reshape((chi, chi))
        rho_inf = rho_inf / np.trace(rho_inf)
        spectral_gap = float(1.0 - np.abs(evals[1])) if len(evals) > 1 else 1.0

        return rho_inf, spectral_gap
