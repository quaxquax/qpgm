"""QuantumBeliefNet: DAG of quantum conditional amplitude tables."""

from collections import deque

from numpy.typing import ArrayLike

from qpgm.core.nodes import AmplitudeNode
from qpgm.core.variables import QVar
from qpgm.graphs.base import GraphicalModel


class QuantumBeliefNet(GraphicalModel):
    """
    Directed Acyclic Graph (DAG) of quantum conditional amplitude tables.
    """

    def __init__(self, nodes: list[AmplitudeNode] | None = None):
        self._nodes: dict[str, AmplitudeNode] = {}
        self._vars: dict[str, QVar] = {}
        self._parents: dict[str, list[str]] = {}
        self._children: dict[str, list[str]] = {}

        if nodes:
            for node in nodes:
                self.add_node(node)

    @property
    def nodes(self) -> list[AmplitudeNode]:
        return list(self._nodes.values())

    @property
    def variables(self) -> list[QVar]:
        return list(self._vars.values())

    def get_node(self, var_name: str) -> AmplitudeNode:
        return self._nodes[var_name]

    def add_node(self, node: AmplitudeNode) -> None:
        child_name = node.child.name
        if child_name in self._nodes:
            raise ValueError(f"Variable '{child_name}' already has a defining node.")

        # Register variables and check dimension consistency
        for v in node.all_vars:
            if v.name in self._vars and self._vars[v.name].dim != v.dim:
                raise ValueError(
                    f"Dimension mismatch for '{v.name}': "
                    f"existing {self._vars[v.name].dim} vs new {v.dim}"
                )
            self._vars[v.name] = v

        parent_names = [p.name for p in node.parents]

        # Tentatively wire edges and verify DAG acyclicity
        self._nodes[child_name] = node
        self._parents[child_name] = parent_names
        self._children.setdefault(child_name, [])
        for p_name in parent_names:
            self._children.setdefault(p_name, []).append(child_name)

        if self._has_cycle():
            # Rollback on cycle detection
            del self._nodes[child_name]
            del self._parents[child_name]
            for p_name in parent_names:
                self._children[p_name].remove(child_name)
            raise ValueError(f"Adding node '{child_name}' creates a directed cycle.")

    def _has_cycle(self) -> bool:
        """Kahn's algorithm for cycle detection."""
        in_degree = {v: len(self._parents.get(v, [])) for v in self._vars}
        queue = deque([v for v, deg in in_degree.items() if deg == 0])
        visited = 0

        while queue:
            curr = queue.popleft()
            visited += 1
            for nxt in self._children.get(curr, []):
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    queue.append(nxt)

        return visited != len(self._vars)

    def do(self, interventions: dict[str, ArrayLike]) -> "QuantumBeliefNet":
        """
        Causal intervention do(X = |psi>):
        Returns a new QuantumBeliefNet with incoming edges to intervened
        variables severed and their nodes replaced by fixed root state vectors.
        """
        new_nodes = []
        for var_name, node in self._nodes.items():
            if var_name in interventions:
                state_vec = interventions[var_name]
                root_node = AmplitudeNode(
                    name=f"do_{var_name}",
                    child=node.child,
                    parents=[],
                    amplitudes=state_vec,
                    validate=True,
                )
                new_nodes.append(root_node)
            else:
                new_nodes.append(node)

        return QuantumBeliefNet(nodes=new_nodes)
