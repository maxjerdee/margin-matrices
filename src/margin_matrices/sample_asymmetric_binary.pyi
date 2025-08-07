from __future__ import annotations

from numpy.typing import ArrayLike

def sample_asymmetric_binary(
    row_sums: ArrayLike,
    column_sums: ArrayLike,
    seed: int | None = None,
) -> tuple[ArrayLike, float]: ...
