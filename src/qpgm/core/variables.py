"""QVar definitions: wire labels & Hilbert space dimensions."""

from dataclasses import dataclass


@dataclass(frozen=True)
class QVar:
    """An immutable random variable / quantum register: a wire label and a
    discrete Hilbert space dimension d."""

    name: str
    dim: int

    def __post_init__(self):
        if self.dim < 1:
            raise ValueError(f"QVar '{self.name}' dimension must be >= 1, got {self.dim}")
