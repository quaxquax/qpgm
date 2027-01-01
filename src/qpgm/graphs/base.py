"""Abstract graphical model container interface."""

from abc import ABC, abstractmethod

from qpgm.core.variables import QVar


class GraphicalModel(ABC):
    """Common interface for models compilable by QuimbCompiler."""

    @property
    @abstractmethod
    def variables(self) -> list[QVar]:
        """All variables/registers in the model."""

    @property
    @abstractmethod
    def nodes(self) -> list:
        """All nodes in the model."""

    def get_var(self, var_name: str) -> QVar:
        for v in self.variables:
            if v.name == var_name:
                return v
        raise KeyError(f"Unknown variable '{var_name}'.")
