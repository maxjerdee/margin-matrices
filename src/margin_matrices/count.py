# Converge to true counts of matrices with given margins
from __future__ import annotations

import logging
import time

import numpy as np
import tqdm

from ._input_output import _check_arguments, _hardcoded_count_check, _simplify_input
from ._util import _log_Dirichlet_multinomial_weight, _log_sum_exp
from .sample import _importance_sample, _use_rowwise
from .sample_rowwise import log_weights_symmetric_rowwise

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def log_count(
    row_sums: list[int],
    column_sums: list[int] | None = None,
    *,
    binary_matrix: bool = False,
    diagonal_sum: int | None = None,
    alpha: float = 1.0,
    max_samples: int = 1000,
    error_target: float = 0.001,
    seed: int | None = None,
    timeout: float = 60.0,
    sampler: str = "rowwise",
    scoring: str = "mix3",
    verbose: bool = False,
) -> tuple[float, float]:
    """
    Converge to the true logarithm of the number of non-negative integer matrices with given margins.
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
    max_samples : int, optional
        Maximum number of samples to take to make estimate. Defaults to 1000.
    error_target : float, optional
        Target absolute error in the logarithm of the count. Defaults to 0.001.
    seed : int, optional
        Seed for the random number generator. Defaults to None.
    timeout : float, optional
        Timeout in seconds. Defaults to 60.0.
    sampler : str, optional
        Importance sampler for symmetric non-negative integer matrices without a diagonal
        constraint. "rowwise" (default) fills one row at a time, choosing each row's loops
        together with its other entries; "legacy" first fixes the total number of loops, which
        becomes very inefficient for heterogeneous row sums. Binary matrices and fixed diagonal
        sums always use the legacy samplers.
    scoring : str, optional
        How the rowwise sampler scores the remaining matrix: "mix3" (default, 3-point mixture
        of Dirichlet-multinomial-family distributions matched to two moments) or "dm" (single
        Dirichlet-multinomial, second order; about 2x faster per sample, less robust).
    verbose : bool, optional
        Whether to print details of calculation. Defaults to False.
    """

    if sampler not in ("rowwise", "legacy"):
        raise ValueError("sampler must be 'rowwise' or 'legacy'")
    if scoring not in ("mix3", "dm"):
        raise ValueError("scoring must be 'mix3' or 'dm'")

    # Check input validity
    _check_arguments(
        row_sums,
        column_sums=column_sums,
        binary_matrix=binary_matrix,
        diagonal_sum=diagonal_sum,
        alpha=alpha,
        max_samples=max_samples,
        error_target=error_target,
        seed=seed,
        timeout=timeout,
        verbose=verbose,
    )

    # Simplify input
    row_sums, column_sums, _ = _simplify_input(
        row_sums,
        column_sums=column_sums,
        binary_matrix=binary_matrix,
        verbose=verbose,
    )

    # Check for hardcoded cases
    hardcoded_result = _hardcoded_count_check(
        row_sums,
        column_sums=column_sums,
        binary_matrix=binary_matrix,
        diagonal_sum=diagonal_sum,
        alpha=alpha,
        verbose=verbose,
    )
    if hardcoded_result is not None:
        if verbose:
            logger.info("Using hardcoded result for count.")
        return (hardcoded_result, 0)

    # Use importance sampling to converge to the true count
    # Set seed if provided
    rng = np.random.default_rng(seed)

    if _use_rowwise(sampler, column_sums, binary_matrix, diagonal_sum):
        return _log_count_rowwise(
            row_sums, alpha, rng, max_samples, error_target, timeout, scoring, verbose
        )


    # Sample the matrices
    min_num_samples = 10  # Minimum number of samples to take
    entropies = []
    log_count_est = 0  # Estimated log count
    log_count_err_est = np.inf  # Estimated error in the log count
    start_time = time.time()  # Start time for timeout

    # Use tqdm progress bar if verbose, otherwise use a simple range
    if verbose:
        progress_bar = tqdm.tqdm(range(max_samples))
        use_progress_bar = True
        progress_iter = progress_bar
    else:
        progress_bar = None
        use_progress_bar = False
        progress_iter = range(max_samples)  # type: ignore[assignment]

    for sample_num in progress_iter:
        # Check for timeout
        elapsed_time = time.time() - start_time
        if elapsed_time > timeout:
            if verbose:
                logger.info("Timeout reached.")
            break

        # Seed to use for this sample
        sample_seed = int(
            rng.integers(0, 2**31 - 1)
        )  # If the integer is too large it screws up the pybind wrapper
        sample, entropy = _importance_sample(
            row_sums,
            binary_matrix=binary_matrix,
            diagonal_sum=diagonal_sum,
            alpha=alpha,
            seed=sample_seed,
            verbose=False,  # Do not print details for each sample
        )

        entropy += _log_Dirichlet_multinomial_weight(
            sample, alpha
        )  # Averaging w(A)/Q(A) to find the partition function, entropy = -log Q(A)

        entropies.append(entropy)
        log_count_est = _log_sum_exp(entropies) - np.log(len(entropies))

        log_E_entropy_2 = _log_sum_exp(2 * np.array(entropies)) - np.log(len(entropies))
        log_E_entropy = _log_sum_exp(entropies) - np.log(len(entropies))
        if (
            log_E_entropy_2 - 2 * log_E_entropy > 0.0001
        ):  # Estimate the error by the standard deviation of the counts
            log_std = 0.5 * (
                np.log(np.exp(0) - np.exp(2 * log_E_entropy - log_E_entropy_2))
                + log_E_entropy_2
            )
            log_count_err_est = np.exp(
                log_std - 0.5 * np.log(len(entropies)) - log_E_entropy
            )
            if use_progress_bar and progress_bar is not None:
                progress_bar.set_postfix_str(
                    f"Log count: {log_E_entropy:.3f} +/- {log_count_err_est:.3f}"
                )
            if (
                log_count_err_est < error_target and sample_num >= min_num_samples
            ):  # Terminate if the error is below the target and we have taken enough samples
                break
        else:  # If all the sampled values are the same, report zero error (and a warning)
            log_count_err_est = 0.0

    if log_count_err_est == 0.0 and verbose:
        logger.warning("All sampled entropies are the same, reporting zero error.")
    return (log_count_est, log_count_err_est)


def _log_count_rowwise(
    row_sums, alpha, rng, max_samples, error_target, timeout, scoring, verbose
) -> tuple[float, float]:
    """Adaptive importance-sampling estimate with the rowwise C++ sampler, drawn in batches."""
    min_num_samples = 10
    start_time = time.time()
    log_weights = np.empty(0)
    log_count_est, log_count_err_est = 0.0, np.inf
    batch = min_num_samples
    while len(log_weights) < max_samples:
        remaining = timeout - (time.time() - start_time)
        if remaining <= 0:
            if verbose:
                logger.info("Timeout reached.")
            break
        new = log_weights_symmetric_rowwise(
            [int(k) for k in row_sums],
            float(alpha),
            int(rng.integers(0, 2**31 - 1)),
            scoring,
            int(min(batch, max_samples - len(log_weights))),
            float(remaining),
        )
        log_weights = np.concatenate([log_weights, new])
        finite = log_weights[np.isfinite(log_weights)]
        if len(finite) == 0:
            batch *= 2
            continue
        shift = finite.max()
        w = np.exp(log_weights - shift)
        log_count_est = float(np.log(w.mean()) + shift)
        log_count_err_est = float(w.std() / np.sqrt(len(w)) / w.mean())
        if verbose:
            logger.info(
                f"{len(w)} samples: log count {log_count_est:.4f} +/- {log_count_err_est:.4f}"
            )
        if len(w) >= min_num_samples and log_count_err_est < error_target:
            break
        batch = min(2 * batch, 1000)
    if log_count_err_est == 0.0 and verbose:
        logger.warning("All sampled weights are the same, reporting zero error.")
    return (log_count_est, log_count_err_est)
