# Checking input validity and hard-code checks for when the count is known.
from __future__ import annotations

import logging

import numpy as np
from numpy.typing import ArrayLike

from ._util import (
    _erdos_gallai_check,
    _gale_ryser_check,
    _log_factorial,
    _log_factorial2,
    _log_binom,
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _check_int(value: int | float, name: str) -> None:
    """Check if a value is an integer or can be converted to an integer."""
    if not isinstance(value, int):
        try:
            value_int = int(value)
            if value_int != value:
                raise ValueError(f"{name} must be an integer.")
            value = value_int
        except ValueError as err:
            raise ValueError(f"{name} must be an integer.") from err


def _check_arguments(
    row_sums: list[int],
    column_sums: list[int] | None = None,
    *,
    binary_matrix: bool = False,
    diagonal_sum: int | None = None,
    index_partition: list[int] | None = None,
    block_sums: ArrayLike | None = None,
    block_diagonal_sums: ArrayLike | None = None,
    alpha: float = 1.0,
    max_samples: int = 1000,
    n_samples: int = 1,
    iterations_per_sample: int = 1000,
    error_target: float = 0.001,
    timeout: float = 60.0,
    seed: int | None = None,
    force_second_order: bool = False,
    allow_pseudo: bool = False,
    importance_sample: bool = False,
    verbose: bool = False,
) -> None:
    """
    Raises errors for invalid arguments.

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
    index_partition : list[int] | None, optional
        Partitioning of the matrix into q blocks. Only available for symmetric matrices.
        Row sum i belongs to block index_partition[i], indexed as 0,...,q - 1.
    block_sums : ArrayLike | None, optional
        Sums of the blocks of the matrix.
        q x q symmetric matrix of non-negative integers with even diagonal entries.
        Defaults to None, meaning no block sums are imposed.
    block_diagonal_sums : ArrayLike | None, optional
        Sums of diagonal entries within the diagonal blocks of the matrix.
        Length q array-like of even non-negative integers.
        Defaults to None, meaning no block diagonal sums are imposed.
    alpha : float, optional
        Dirichlet-multinomial parameter greater than or equal to 0 to weigh the matrices in the sum.
        A value of 1 gives the uniform count of matrices. Defaults to 1.
    max_samples : int, optional
        Maximum number of samples to take to make estimate. Defaults to 1000.
    n_samples : int, optional
        Number of samples to take. Defaults to 1.
    iterations_per_sample : int, optional
        Number of iterations (rewiring steps) to run for each sample. Defaults to 1000.
    error_target : float, optional
        Target absolute error in the logarithm of the count. Defaults to 0.001.
    timeout : float, optional
        Timeout in seconds. Defaults to 60.0.
    seed : int, optional
        Seed for the random number generator. Defaults to None.
    force_second_order : bool, optional
        Whether to force the second-order moment matching even when higher order matching is available.
    allow_pseudo : bool, optional
        Whether to allow pseudo-distributions for moment-matching in the estimation.
        Can improve typical performance at the cost of estimate stability. Defaults to False.
    importance_sample : bool, optional
        Whether to use importance sampling to sample matrices.
        If True, returns a tuple of (sampled_matrix, log_probability).
    verbose : bool, optional
        Whether to print details of calculation. Defaults to False.
    """

    if verbose:
        logger.info(
            f"Checking arguments row_sums = {row_sums}, column_sums = {column_sums}, alpha = {alpha}, binary_matrix = {binary_matrix}, diagonal_sum = {diagonal_sum}, index_partition = {index_partition}, block_sums = {block_sums}, block_diagonal_sums = {block_diagonal_sums}"
        )

    # Checking variables that define the space of matrices
    if not isinstance(row_sums, (list, np.ndarray)):
        raise TypeError(
            "row_sums must be a list or numpy array of non-negative integers."
        )
    # Check/convert the type of the entries of row_sums to int
    for i in range(len(row_sums)):
        if not isinstance(row_sums[i], int):
            try:
                row_sums_i_int = int(row_sums[i])
                if row_sums_i_int != row_sums[i]:
                    raise ValueError("row_sums must contain integers.")
                row_sums[i] = row_sums_i_int
            except (ValueError, TypeError) as err:
                raise ValueError("row_sums must contain integers.") from err
    if not all(x >= 0 for x in row_sums):
        raise ValueError("row_sums must contain non-negative integers.")
    if not isinstance(binary_matrix, bool):
        raise TypeError("binary_matrix must be a boolean.")
    if column_sums is None:  # Symmetric matrices
        if binary_matrix and any(x > len(row_sums) - 1 for x in row_sums):
            raise ValueError(
                "For symmetric binary matrices, entries of row_sums cannot exceed the number of rows minus one."
            )
        if diagonal_sum is not None:
            _check_int(diagonal_sum, "diagonal_sum")
            if diagonal_sum < 0:
                raise ValueError("diagonal_sum must be non-negative.")
            if diagonal_sum % 2 != 0:
                raise ValueError(
                    "diagonal_sum must be even for symmetric matrices with even diagonal entries."
                )
        if index_partition is not None:
            if not isinstance(index_partition, list):
                raise TypeError("index_partition must be a list of integers.")
            if len(index_partition) != len(row_sums):
                raise ValueError(
                    "index_partition must have the same length as row_sums."
                )
            if any(not isinstance(x, int) or x < 0 for x in index_partition):
                raise ValueError("index_partition must contain non-negative integers.")
            # Number of blocks
            num_blocks = max(index_partition) + 1
            if block_sums is None:
                raise ValueError(
                    "block_sums must be provided if index_partition is specified."
                )
            if not isinstance(block_sums, (list, np.ndarray)):
                raise TypeError(
                    "block_sums must be a list or numpy array of non-negative integers."
                )
            if block_sums.shape != (num_blocks, num_blocks):
                raise ValueError(
                    f"block_sums must be a {num_blocks} x {num_blocks} matrix."
                )
            if not all(isinstance(x, int) and x >= 0 for x in block_sums.flatten()):
                raise ValueError("block_sums must contain non-negative integers.")
            if not all(block_sums[i, i] % 2 == 0 for i in range(num_blocks)):
                raise ValueError(
                    "Diagonal entries of block_sums must be even for symmetric matrices with even diagonal entries."
                )
            if block_diagonal_sums is not None:
                if not isinstance(block_diagonal_sums, (list, np.ndarray)):
                    raise TypeError(
                        "block_diagonal_sums must be a list or numpy array of non-negative integers."
                    )
                if len(block_diagonal_sums) != num_blocks:
                    raise ValueError(
                        "block_diagonal_sums must have the same length as the number of blocks in index_partition."
                    )
                if not all(isinstance(x, int) and x >= 0 for x in block_diagonal_sums):
                    raise ValueError(
                        "block_diagonal_sums must contain non-negative integers."
                    )
                if not all(x % 2 == 0 for x in block_diagonal_sums):
                    raise ValueError("block_diagonal_sums must contain even integers.")
    else:  # Asymmetric matrices
        if not isinstance(column_sums, (list, np.ndarray)):
            raise TypeError(
                "column_sums must be a list or numpy array of non-negative integers."
            )
        # Check/convert the type of the entries of column_sums to int
        for i in range(len(column_sums)):
            if not isinstance(column_sums[i], int):
                try:
                    column_sums_i_int = int(column_sums[i])
                    if column_sums_i_int != column_sums[i]:
                        raise ValueError("column_sums must contain integers.")
                    column_sums[i] = column_sums_i_int
                except (ValueError, TypeError) as err:
                    raise ValueError("column_sums must contain integers.") from err
        if not all(x >= 0 for x in column_sums):
            raise ValueError("column_sums must contain non-negative integers.")
        # Check that the row sums and column sums are compatible
        if sum(row_sums) != sum(column_sums):
            raise ValueError("Row sums and column sums must sum to the same value.")
        if diagonal_sum is not None:
            raise ValueError("diagonal_sum is not supported for asymmetric matrices.")
        if binary_matrix and (
            any(x > len(column_sums) for x in row_sums)
            or any(x > len(row_sums) for x in column_sums)
        ):
            raise ValueError(
                "For binary matrices, entries of row_sums cannot exceed the number of columns and vice-versa."
            )
        if index_partition is not None:
            raise ValueError(
                "index_partition is not supported for asymmetric matrices."
            )
        if block_sums is not None:
            raise ValueError("block_sums is not supported for asymmetric matrices.")
        if block_diagonal_sums is not None:
            raise ValueError(
                "block_diagonal_sums is not supported for asymmetric matrices."
            )

    # Checking other parameters
    if not isinstance(alpha, (int, float)):
        raise TypeError("alpha must be a float or integer.")
    if alpha <= 0:
        raise ValueError(
            "alpha must be positive."
        )  # TODO: Include support for alpha = 0.
    _check_int(max_samples, "max_samples")
    if max_samples <= 0:
        raise ValueError("max_samples must be a positive integer.")
    _check_int(n_samples, "n_samples")
    if n_samples <= 0:
        raise ValueError("n_samples must be a positive integer.")
    _check_int(iterations_per_sample, "iterations_per_sample")
    if iterations_per_sample <= 0:
        raise ValueError("iterations_per_sample must be a positive integer.")
    if not isinstance(error_target, (int, float)) or error_target <= 0:
        raise ValueError("error_target must be a positive number.")
    if not isinstance(timeout, (int, float)) or timeout <= 0:
        raise ValueError("timeout must be a positive number.")
    if seed is not None:
        _check_int(seed, "seed")
    if not isinstance(force_second_order, bool):
        raise TypeError("force_second_order must be a boolean.")
    if not isinstance(allow_pseudo, bool):
        raise TypeError("allow_pseudo must be a boolean.")
    if not isinstance(importance_sample, bool):
        raise TypeError("importance_sample must be a boolean.")
    if not isinstance(verbose, bool):
        raise TypeError("verbose must be a boolean.")

    # If we get here the arguments are valid


def _simplify_input(
    row_sums: list[int],
    column_sums: list[int] | None = None,
    *,
    binary_matrix: bool = False,
    index_partition: list[int] | None = None,
    verbose: bool = False,
) -> tuple[ArrayLike, ArrayLike | None, list[int] | None]:
    """
    Simplify the input arguments for sampling or counting matrices.

    Parameters
    ----------
    row_sums : list[int] | ArrayLike
        Row sums of the matrix. Array-like of non-negative integers.
    column_sums : list[int] | None, optional
        Column sums of the matrix. Array-like of non-negative integers.
        If None, only consider symmetric matrices (with even diagonal entries). Defaults to None.
    binary_matrix : bool, optional
        Whether the matrix is binary (0 or 1) instead of non-negative integer valued.
    index_partition : list[int] | None, optional
        Partitioning of the matrix into q blocks. Only available for symmetric matrices.
        Row sum i belongs to block index_partition[i], indexed as 0,...,q - 1.
    verbose : bool, optional
        Whether to print details of calculation. Defaults to False.

    Returns
    -------
    tuple of (ArrayLike, ArrayLike or None, list of int or None)
        Simplified row_sums, column_sums, index_partition.

    """
    row_sums = np.array(row_sums, dtype=int)

    if verbose:
        logger.info(
            f"Simplifying input: row_sums={row_sums}, column_sums={column_sums}, binary_matrix={binary_matrix}, index_partition={index_partition}"
        )

    if column_sums is None:  # Symmetric matrices
        if binary_matrix:
            removed_row_indices = np.where(row_sums == 0)[0]
            full_row_indices = np.where(row_sums == len(row_sums) - 1)[0]
        else:  # Non-negative integer matrices
            removed_row_indices = np.where(row_sums == 0)[0]
            full_row_indices = []
        if len(removed_row_indices) > 0:
            row_sums = np.delete(row_sums, removed_row_indices)
            if verbose:
                logger.info(
                    f"Removed {len(removed_row_indices)} rows in simplification."
                )
            if index_partition is not None:
                index_partition = np.delete(index_partition, removed_row_indices)

        if len(full_row_indices) > 0:
            row_sums = np.delete(row_sums, full_row_indices)
            # Subtract off the number of full rows from the remaining row sums
            row_sums = row_sums - len(full_row_indices)
            if verbose:
                logger.info(
                    f"Removed {len(full_row_indices)} full rows in simplification."
                )
        if len(removed_row_indices) > 0 or len(full_row_indices) > 0:
            _simplify_input(
                row_sums,
                column_sums,
                binary_matrix=binary_matrix,
                index_partition=index_partition,
                verbose=verbose,
            )
    else:  # Asymmetric matrices
        column_sums = np.array(column_sums, dtype=int)
        if binary_matrix:
            removed_row_indices = np.where(
                (row_sums == 0) | (row_sums == len(column_sums))
            )[0]
            removed_column_indices = np.where(
                (column_sums == 0) | (column_sums == len(row_sums))
            )[0]
        else:
            removed_row_indices = np.where(row_sums == 0)[0]
            removed_column_indices = np.where(column_sums == 0)[0]
        if len(removed_row_indices) > 0:
            row_sums = np.delete(row_sums, removed_row_indices)
            if verbose:
                logger.info(
                    f"Removed {len(removed_row_indices)} rows in simplification."
                )
        if len(removed_column_indices) > 0:
            column_sums = np.delete(column_sums, removed_column_indices)
            if verbose:
                logger.info(
                    f"Removed {len(removed_column_indices)} columns in simplification."
                )

    # Flipping 0 <-> 1 for binary matrices if most entries are 1
    if binary_matrix:
        if column_sums is None:  # Symmetric matrices
            total_spaces = len(row_sums) * (len(row_sums) - 1)
        else:
            total_spaces = len(row_sums) * len(column_sums)
        if sum(row_sums) > total_spaces // 2:
            if column_sums is None:
                row_sums = [len(row_sums) - 1 - x for x in row_sums]
            else:
                row_sums = [len(column_sums) - x for x in row_sums]
                column_sums = [len(row_sums) - x for x in column_sums]
            if verbose:
                logger.info("Flipped binary matrix: 0 <-> 1")
            return _simplify_input(
                row_sums,
                column_sums,
                binary_matrix=binary_matrix,
                index_partition=index_partition,
                verbose=verbose,
            )

    return row_sums, column_sums, index_partition


def _hardcoded_count_check(
    row_sums: list[int],
    column_sums: list[int] | None = None,
    *,
    binary_matrix: bool = False,
    diagonal_sum: int | None = None,
    index_partition: list[int] | None = None,
    block_sums: ArrayLike | None = None,
    block_diagonal_sums: ArrayLike | None = None,
    alpha: float = 1.0,
    verbose: bool = False,
) -> float | None:
    """
    Check if the count of matrices with given margins is known and return it if so.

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
    index_partition : list[int] | None, optional
        Partitioning of the matrix into q blocks. Only available for symmetric matrices.
        Row sum i belongs to block index_partition[i], indexed as 0,...,q - 1.
    block_sums : ArrayLike | None, optional
        Sums of the blocks of the matrix.
        q x q symmetric matrix of non-negative integers with even diagonal entries.
        Defaults to None, meaning no block sums are imposed.
    block_diagonal_sums : ArrayLike | None, optional
        Sums of diagonal entries within the diagonal blocks of the matrix.
        Length q array-like of even non-negative integers.
        Defaults to None, meaning no block diagonal sums are imposed.
    alpha : float, optional
        Dirichlet-multinomial parameter greater than or equal to 0 to weigh the matrices in the sum.
        A value of 1 gives the uniform count of matrices. Defaults to 1.
    verbose : bool, optional
        Whether to print verbose output for debugging purposes. Defaults to False.

    Returns
    -------
    float or None
        The known count of matrices with given margins, or None if not known.

    """

    # TODO: Add explicit treatment of alpha = inf, for which we can often find the exact answer.
    # TODO: Add block_sums, for the non-negative case we can detect when a margin is graphical (off-diagonal blocks add to the block diagonal sums).

    row_sums = np.array(row_sums, dtype=int)
    total = np.sum(row_sums)
    length = len(row_sums)
    if column_sums is None:  # Symmetric matrix, even diagonal entries
        if total % 2 != 0:
            if verbose:
                logger.info(
                    "No matrices: matrix total is odd, but matrix is symmetric."
                )
            return float("-inf")

        # Explicit case where each margin is 1, applies whether binary_matrix is True or False
        if total == length and block_sums is None:
            if diagonal_sum is not None and diagonal_sum != 0:
                if verbose:
                    logger.info("No matrices: all row sums are 1, so the (even) diagonal is 0.")
                return float("-inf")
            if verbose:
                logger.info("Hardcoded case: margin all 1s")
            # n!/n!! perfect matchings, each with length/2 unit entries of weight alpha
            return _log_factorial(length) - _log_factorial2(length) + length / 2 * np.log(alpha)

        if binary_matrix:
            # Check the provided margin satisfies the Erdos-Gallai condition
            if not _erdos_gallai_check(row_sums):
                if verbose:
                    logger.info(
                        "No matrices: row sums do not satisfy the Erdos-Gallai condition."
                    )
                return float("-inf")
        elif diagonal_sum is not None:
            # Compute the range of possible diagonal_sums that can be achieved given the margin
            m_out = total / 2 - diagonal_sum / 2
            m_in_min = 0
            m_in_max = 0
            for k in row_sums:
                # Consider range of each potential diagonal entry
                m_in_min += max(0, np.ceil((k - m_out) / 2))
                m_in_max += np.floor(k / 2)
            if diagonal_sum < 2 * m_in_min or diagonal_sum > 2 * m_in_max:
                if verbose:
                    logger.info("No matrices: diagonal sum is outside possible range.")
                return float("-inf")

            # No off-diagonal entries
            if diagonal_sum == total:
                if verbose:
                    logger.info(
                        "Hardcoded case: no off-diagonal entries, unique matrix."
                    )
                # Unique matrix A = diag(row_sums), weight prod_i C(k_i/2 + alpha - 1, alpha - 1)
                return float(
                    sum(_log_binom(k / 2 + alpha - 1, alpha - 1) for k in row_sums)
                )

    else:  # Asymmetric matrix
        column_sums = np.array(column_sums, dtype=int)
        # Check the provided margin satisfies the Gale-Ryser condition
        if binary_matrix and not _gale_ryser_check(row_sums, column_sums):
            if verbose:
                logger.info(
                    "No matrices: margins do not satisfy the Gale-Ryser condition."
                )
            return float("-inf")

    return None  # No hardcoded case found
