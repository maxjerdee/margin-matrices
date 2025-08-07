from __future__ import annotations

from numpy.typing import ArrayLike

def sample_symmetric_binary(
    row_sums: ArrayLike,
    seed: int | None = None,
    verbose: bool = False,
) -> tuple[ArrayLike, float]: ...
