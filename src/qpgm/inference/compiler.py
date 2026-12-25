"""QuimbCompiler: compiles qpgm graph models into quimb tensor networks.

Two modes:

* ``to_coherent_tn``: single-sided amplitude network. Each AmplitudeNode is
  one tensor whose indices are the variable names (parent variables shared
  between nodes become hyper-indices). Contraction yields a complex
  amplitude.

* ``to_decohered_tn``: double-sided ket/bra density network. Each node is
  cloned into a KET tensor (``{var}_ket`` indices) and a BRA tensor
  (``{var}_bra`` indices, conjugated data). Per-variable wire routing:

    - ``var in query_vars``: ``{var}_ket`` / ``{var}_bra`` remain distinct
      and open, yielding the unnormalized reduced density matrix.
    - ``var in evidence``: projectors attached to both ket and bra wires
      (v1: projective basis evidence only).
    - ``var in coherent_vars``: ket and bra indices stay *distinct* and are
      summed independently as internal indices — this is exactly what
      preserves interference across hidden nodes (tracing forces the two
      copies to agree, i.e. kills the off-diagonals).
    - all other latent variables (default): ``{var}_bra`` is fused into
      ``{var}_ket`` via ``tn.reindex_``, an exact partial trace.
"""

from autoray import numpy as anp
import quimb.tensor as qtn
from numpy.typing import ArrayLike

from qpgm.graphs.base import GraphicalModel


class QuimbCompiler:

    @staticmethod
    def to_coherent_tn(
        model: GraphicalModel,
        evidence: dict[str, ArrayLike] | None = None,
    ) -> qtn.TensorNetwork:
        """Single-sided amplitude TN; contract to a complex amplitude."""
        tensors = []
        for node in model.nodes:
            tensors.append(qtn.Tensor(
                data=node.data,
                inds=[v.name for v in node.all_vars],
                tags={node.name, "AMP"},
            ))
        for var_name, ket in (evidence or {}).items():
            tensors.append(qtn.Tensor(
                data=anp.conj(anp.asarray(ket)),
                inds=[var_name],
                tags={"OBS", var_name},
            ))
        return qtn.TensorNetwork(tensors)

    @staticmethod
    def to_decohered_tn(
        model: GraphicalModel,
        query_vars: list[str] | tuple = (),
        evidence: dict[str, ArrayLike] | None = None,
        coherent_vars: list[str] | tuple | None = None,
    ) -> qtn.TensorNetwork:
        """Double-sided ket/bra density TN with per-variable wire routing."""
        evidence = evidence or {}
        coherent_vars = set(coherent_vars or ())
        query_vars = set(query_vars)

        known = {v.name for v in model.variables}
        for group, names in (("query_vars", query_vars),
                             ("evidence", set(evidence)),
                             ("coherent_vars", coherent_vars)):
            unknown = names - known
            if unknown:
                raise ValueError(f"{group} not in model: {sorted(unknown)}")

        keep_split = query_vars | coherent_vars | set(evidence)

        tensors = []
        for node in model.nodes:
            tensors.append(qtn.Tensor(
                data=node.data,
                inds=[f"{v.name}_ket" for v in node.all_vars],
                tags={node.name, "KET"},
            ))
            tensors.append(qtn.Tensor(
                data=anp.conj(node.data),
                inds=[f"{v.name}_bra" for v in node.all_vars],
                tags={node.name, "BRA"},
            ))
        tn = qtn.TensorNetwork(tensors)

        # Evidence projectors: <e| on the ket wire, |e>*^T on the bra wire.
        for var_name, ket in evidence.items():
            vec = anp.asarray(ket)
            tn &= qtn.Tensor(data=anp.conj(vec), inds=[f"{var_name}_ket"],
                             tags={"OBS", var_name, "KET"})
            tn &= qtn.Tensor(data=vec, inds=[f"{var_name}_bra"],
                             tags={"OBS", var_name, "BRA"})

        # Partial trace over all remaining latent variables.
        for v in model.variables:
            if v.name not in keep_split:
                tn.reindex_({f"{v.name}_bra": f"{v.name}_ket"})

        return tn
