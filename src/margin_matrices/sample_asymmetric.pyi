from __future__ import annotations

from numpy.typing import ArrayLike

def sample_asymmetric(
    row_sums: ArrayLike,
    column_sums: ArrayLike,
    alpha: float = 1.0,
    seed: int | None = None,
) -> tuple[ArrayLike, float]: ...
