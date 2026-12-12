# Sample matrices with given margins
from __future__ import annotations

import logging

import numpy as np
from numpy.typing import ArrayLike

from ._input_output import _check_arguments, _hardcoded_count_check
from .sample_rowwise import sample_symmetric_rowwise
from .sample_symmetric import sample_symmetric
from .sample_symmetric_binary import sample_symmetric_binary

# from .sample_asymmetric import sample_asymmetric
# from .sample_asymmetric_binary import sample_asymmetric_binary

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _use_rowwise(sampler, column_sums, binary_matrix, diagonal_sum) -> bool:
    """Whether the rowwise sampler applies (symmetric, non-binary, unconstrained diagonal)."""
    return (
        sampler == "rowwise"
        and column_sums is None
        and not binary_matrix
        and diagonal_sum is None
    )


def _importance_sample(
    row_sums: list[int],
    column_sums: list[int] | None = None,
    *,
    binary_matrix: bool = False,
    diagonal_sum: int | None = None,
    alpha: float = 1.0,
    seed: int | None = None,
    timeout: float = 60.0,
    sampler: str = "rowwise",
    scoring: str = "mix3",
    verbose: bool = False,
) -> tuple[float, float]:
    """
    Sequentially importance sample a single matrix with given margins.
    This generates independent samples approximately from the specified distribution.
    The true sampling entropy (minus log probability) is returned as the second element of the tuple.

    Parameters
    ----------
    row_sums : list[int] | ArrayLike
        Row sums of the matrix. Array-like of non-negative integers.
    column_sums : list[int] | None, optional
        Column sums of the matrix. Array-like of non-negative integers.
        If None, only consider symmetric matrices (with even diagonal entries). Defaults to None.
    binary_matrix : bool, optional
        Whether the matrix is binary (0 or 1) instead of non-negative integer valued.
    diagonal_sum : int | None, optional
        Sum of the diagonal elements of the matrix.
        Defaults to None, meaning no constraint on the diagonal.
    alpha : float, optional
        Dirichlet-multinomial parameter greater than or equal to 0 to weigh the matrices in the sum.
        A value of 1 gives the uniform count of matrices. Defaults to 1.
    seed : int, optional
        Seed for the random number generator. Defaults to None.
    timeout : float, optional
        Timeout in seconds. Defaults to 60.0.
    verbose : bool, optional
        Whether to print details of calculation. Defaults to False.

    Returns
    -------
    tuple of (float, float)
        A sampled matrix and the minus log probability (entropy) that matrix was sampled.

    """

    # Seeding the sampler
    seed = int(np.random.default_rng().integers(2**30)) if seed is None else int(seed)

    if _use_rowwise(sampler, column_sums, binary_matrix, diagonal_sum):
        return sample_symmetric_rowwise(
            [int(k) for k in row_sums], float(alpha), seed, scoring
        )

    # Convert inputs to be read by the C++ code
    diagonal_sum = (
        diagonal_sum if diagonal_sum is not None else -1
    )  # -1 means no constraint

    # TODO: Pass timeout to C++ code and have it stop if it exceeds the timeout

    # Call the appropriate C++ sampling function
    if column_sums is None:  # Symmetric matrices
        if binary_matrix:  # Binary matrices
            return sample_symmetric_binary(row_sums, seed, verbose)
        # Non-negative integer valued matrices
        return sample_symmetric(row_sums, diagonal_sum, alpha, seed, verbose)
    # Non-symmetric matrices
    raise NotImplementedError(
        "Sampling non-symmetric matrices is not implemented yet. "
        "Please use the symmetric sampling functions."
    )
    # if binary_matrix:
    #     return sample_asymmetric_binary(row_sums, column_sums, seed)
    # else:
    #     return sample_asymmetric(row_sums, column_sums, alpha, seed)


def _MCMC_samples(
    initial_matrix: ArrayLike,
    row_sums: list[int],
    column_sums: list[int] | None = None,
    *,
    binary_matrix: bool = False,
    diagonal_sum: int | None = None,
    alpha: float = 1.0,
    n_samples: int = 1,
    iterations_per_sample: int = 1000,
    seed: int | None = None,
    timeout: float = 60.0,
    verbose: bool = False,
) -> ArrayLike:
    """
    Use Markov Chain Monte Carlo (MCMC) to sample matrices with given margins.
    Start with a valid element of the ensemble and perform rewiring steps to sample from the distribution.

    Parameters
    ----------
    initial_matrix : ArrayLike
        Initial matrix to start the MCMC sampling from.
    row_sums : list[int] | ArrayLike
        Row sums of the matrix. Array-like of non-negative integers.
    column_sums : list[int] | None, optional
        Column sums of the matrix. Array-like of non-negative integers.
        If None, only consider symmetric matrices (with even diagonal entries). Defaults to None.
    binary_matrix : bool, optional
        Whether the matrix is binary (0 or 1) instead of non-negative integer valued.
    diagonal_sum : int | None, optional
        Sum of the diagonal elements of the matrix.
        Defaults to None, meaning no constraint on the diagonal.
    alpha : float, optional
        Dirichlet-multinomial parameter greater than or equal to 0 to weigh the matrices in the sum.
        A value of 1 gives the uniform count of matrices. Defaults to 1.
    n_samples : int, optional
        Number of samples to take. Defaults to 1.
    iterations_per_sample : int, optional
        Number of iterations (rewiring steps) to run for each sample. Defaults to 1000.
    seed : int | None, optional
        Seed for the random number generator. Defaults to None.
    timeout : float, optional
        Timeout in seconds. Defaults to 60.0.
    verbose : bool, optional
        Whether to print details of calculation. Defaults to False.

    """

    # TODO: Code up the MCMC sampling procedure (in c++) and wrap it here.

    return [initial_matrix]


def samples(
    row_sums: list[int],
    column_sums: list[int] | None = None,
    *,
    binary_matrix: bool = False,
    diagonal_sum: int | None = None,
    alpha: float = 1.0,
    n_samples: int = 1,
    iterations_per_sample: int = 1000,
    importance_sample: bool = False,
    seed: int | None = None,
    timeout: float = 60.0,
    sampler: str = "rowwise",
    scoring: str = "mix3",
    verbose: bool = False,
) -> ArrayLike[ArrayLike] | ArrayLike[tuple[ArrayLike, float]]:
    """
    Sample non-negative integer matrices with given margins.
    Not available for block sum constraints.

    Parameters
    ----------
    row_sums : list[int] | ArrayLike
        Row sums of the matrix. Array-like of non-negative integers.
    column_sums : list[int] | None, optional
        Column sums of the matrix. Array-like of non-negative integers.
        If None, only consider symmetric matrices (with even diagonal entries). Defaults to None.
    binary_matrix : bool, optional
        Whether the matrix is binary (0 or 1) instead of non-negative integer valued.
    diagonal_sum : int | None, optional
        Sum of the diagonal elements of the matrix.
        Defaults to None, meaning no constraint on the diagonal.
    alpha : float, optional
        Dirichlet-multinomial parameter greater than or equal to 0 to weigh the matrices in the sum.
        A value of 1 gives the uniform count of matrices. Defaults to 1.
    n_samples : int, optional
        Number of samples to take. Defaults to 1.
    iterations_per_sample : int, optional
        Number of iterations (rewiring steps) to run for each sample. Defaults to 1000.
    importance_sample : bool, optional
        Whether to use importance sampling to sample matrices.
        If True, returns a tuple of (sampled_matrix, log_probability).
        If False, returns only the sampled matrix. Defaults to False.
    seed : int, optional
        Seed for the random number generator. Defaults to None.
    timeout : float, optional
        Timeout in seconds. Defaults to 60.0.
    sampler : str, optional
        "rowwise" (default) or "legacy" importance sampler; see `log_count`.
    scoring : str, optional
        "mix3" (default) or "dm" scoring for the rowwise sampler; see `log_count`.
    verbose : bool, optional
        Whether to print details of calculation. Defaults to False.

    Returns
    -------
    tuple of (ArrayLike, float | tuple[float, float])
        If `importance_sample` is True, returns a tuple of sampled matrices and their log probabilities.
        If `importance_sample` is False, returns only the sampled matrices.

    """

    # Check input validity
    _check_arguments(
        row_sums=row_sums,
        column_sums=column_sums,
        binary_matrix=binary_matrix,
        diagonal_sum=diagonal_sum,
        alpha=alpha,
        n_samples=n_samples,
        iterations_per_sample=iterations_per_sample,
        seed=seed,
        timeout=timeout,
        verbose=verbose,
    )

    # Note that we will not simplify the input before passing to the C++ code, since we would need to undo that simplification when returning samples.
    # TODO: Allow input simplifications

    # Check if any matrices are possible
    hardcoded_result = _hardcoded_count_check(
        row_sums,
        column_sums=column_sums,
        binary_matrix=binary_matrix,
        diagonal_sum=diagonal_sum,
        alpha=alpha,
        verbose=verbose,
    )
    if hardcoded_result is not None and hardcoded_result == float("-inf"):
        # Show the reason for the impossibility
        _hardcoded_count_check(
            row_sums,
            column_sums=column_sums,
            binary_matrix=binary_matrix,
            diagonal_sum=diagonal_sum,
            alpha=alpha,
            verbose=True,  # Logs error
        )
        raise ValueError("No matrices are possible with the given conditions.")

    # Independent seeds for each importance sample (one seed used to be reused for all)
    seed_rng = np.random.default_rng(seed)

    def _next_seed() -> int:
        return int(seed_rng.integers(0, 2**31 - 1))

    # Get an initial importance sample to seed the MCMC process
    initial_matrix, entropy = _importance_sample(
        row_sums=row_sums,
        column_sums=column_sums,
        binary_matrix=binary_matrix,
        diagonal_sum=diagonal_sum,
        alpha=alpha,
        seed=_next_seed(),
        timeout=timeout,
        sampler=sampler,
        scoring=scoring,
        verbose=verbose,
    )

    # When alpha = infty and there is no block sum constraint, give a warning that simple stub matching is an efficient way to produce such a sample, although not implemented in this package.
    if verbose and alpha == float("inf") and binary_matrix:
        logger.warning(
            "When alpha is infinity (multinomial distribution), stub matching can be used to efficiently sample the distribution, but is not implemented in this package."
        )
        # TODO: Implement stub matching sampling

    # Get samples
    if importance_sample:  # All importance samples
        sample_entropy_tuples = [(initial_matrix, entropy)]
        for _ in range(n_samples - 1):
            sample, log_prob = _importance_sample(
                row_sums=row_sums,
                column_sums=column_sums,
                binary_matrix=binary_matrix,
                diagonal_sum=diagonal_sum,
                alpha=alpha,
                seed=_next_seed(),
                timeout=timeout,
                sampler=sampler,
                scoring=scoring,
                verbose=verbose,
            )
            sample_entropy_tuples.append((sample, log_prob))
        return sample_entropy_tuples
    # MCMC samples, initialized from importance sample
    return _MCMC_samples(
        initial_matrix=initial_matrix,
        row_sums=row_sums,
        column_sums=column_sums,
        binary_matrix=binary_matrix,
        diagonal_sum=diagonal_sum,
        alpha=alpha,
        n_samples=n_samples,
        iterations_per_sample=iterations_per_sample,
        seed=seed,
        timeout=timeout,
        verbose=verbose,
    )
