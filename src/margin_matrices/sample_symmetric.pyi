from __future__ import annotations

from numpy.typing import ArrayLike

def sample_symmetric(
    row_sums: ArrayLike,
    diagonal_sum: int | None = None,
    alpha: float = 1.0,
    seed: int | None = None,
    verbose: bool = False,
) -> tuple[ArrayLike, float]: ...
