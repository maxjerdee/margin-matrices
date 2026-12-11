# Rapid, analytic estimates of matrix counts
from __future__ import annotations

import logging

import numpy as np
from numpy.typing import ArrayLike

from ._input_output import _check_arguments, _hardcoded_count_check, _simplify_input
from ._util import _log_binom, _log_c, _log_P_dirichlet_multinomial, _log_sum_exp

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _symmetric_block_variance(
    total: int,
    length: int,
    *,
    diagonal_sum: int | None = None,
    alpha: float = 1.0,
    binary_matrix: bool = False,
) -> float:
    """
    Variance of each row sum entry for a symmetric length x length block with given total and alpha Dirichlet-multinomial weight.

    Parameters
    ----------
    total : int
        Total sum of the block. Must be even.
    length : int
        Block is length x length.
    diagonal_sum : int or None, optional
        Sum of the diagonal elements. If None, no constraint is applied.
    alpha : float, optional
        Dirichlet-multinomial parameter for weighting the matrices in the sum. Defaults to 1.0.
    binary_matrix : bool, optional
        Whether the matrix is binary (0 or 1) instead of non-negative integer valued.

    Returns
    -------
    float
        Variance of each row sum entry
    """
    assert total % 2 == 0, "Total must be even for symmetric matrices."

    if not binary_matrix:  # Non-negative integer matrix
        if diagonal_sum is None:  # Unconstrained diagonal
            return (
                (-2 + length + length**2)
                * total
                * (alpha * length * (1 + length) + total)
            ) / (length**2 * (1 + length) * (2 + alpha * length * (1 + length)))
        # Constrained diagonal
        return (
            diagonal_sum
            * (
                alpha * (-1 + length) * length * (6 + length * (-1 + alpha * length))
                + diagonal_sum
                * (-4 + 3 * length + alpha * length * (-1 + (-1 + length) * length))
            )
            + (-2 + length)
            * (1 + alpha * length)
            * (-2 * diagonal_sum + alpha * (-1 + length) * length)
            * total
            + (-2 + length) * (1 + alpha * length) * total**2
        ) / (length**2 * (1 + alpha * length) * (2 + alpha * (-1 + length) * length))
    # Binary matrix
    return -(
        (total * (total + length - length**2)) / (length**2 * (1 + length))
    )  # Binary matrix variance formula


def _asymmetric_block_variance(
    total: int,
    length: int,
    depth: int,
    *,
    column_sums: list[int] | None = None,
    alpha: float = 1.0,
    binary_matrix: bool = False,
) -> float:
    """
    Variance of each row sum entry for an asymmetric length x depth block with given total and alpha Dirichlet-multinomial weight.

    Parameters
    ----------
    total : int
        Total sum of the block.
    length : int
        Length of the block.
    depth : int
        Depth of the block.
    column_sums : list[int] or None, optional
        Sums of the columns. If None, no constraint is applied.
    alpha : float, optional
        Dirichlet-multinomial parameter for weighting the matrices in the sum. Defaults to 1.0.
    binary_matrix : bool, optional
        Whether the matrix is binary (0 or 1) instead of non-negative integer valued.

    Returns
    -------
    float
        Variance of each row sum entry.
    """

    if column_sums is not None:  # Column sums provided
        column_sums_squared = np.sum(np.square(column_sums))
        if not binary_matrix:
            return ((-1 + length) * (column_sums_squared + alpha * length * total)) / (
                length**2 * (1 + alpha * length)
            )
        # Binary matrix
        return (-column_sums_squared + length * total) / length**2
    if not binary_matrix:
        return ((-1 + length) * total * (alpha * depth * length + total)) / (
            length**2 * (1 + alpha * depth * length)
        )
    # Binary matrix
    return ((-1 + length) * (depth * length - total) * total) / (
        length**2 * (-1 + depth * length)
    )


def _variance_to_alpha(
    variance: float,
    total: int,
    length: int,
    allow_pseudo: bool = True,
    verbose: bool = False,
) -> float:
    """
    Find the parameter alpha for which the variance of the entries of a Dirichlet-Multinomial distribution with given total and length is equal to the specified variance.

    Parameters
    ----------
    variance : float
        Variance to be matched.
    total : int
        Total sum of the vector.
    length : int
        Length of the vector.
    allow_pseudo : bool, optional
        Whether to allow the use of negative alpha values when moment matching. Defaults to True.
    verbose : bool, optional
        Whether to print details of calculation. Defaults to False.

    Returns
    -------
    float
        Dirichlet-Multinomial parameter alpha.
    """
    numerator = (-1 + length) * total**2 - length**2 * variance
    denominator = length * (total - length * total + length**2 * variance)
    if denominator == 0:
        if verbose:
            logger.warning("Denominator is zero, returning infinity for alpha.")
        return float("inf")  # Avoid division by zero
    alpha = numerator / denominator

    if not allow_pseudo and alpha < 0:
        if verbose:
            logger.warning(
                f"Moment-matching alpha = {alpha:.3f} is negative, which is not a valid Dirichlet-Multinomial parameter. Returning infinity."
            )
        # alpha = inf is the closest we can get to matching the variance
        return float("inf")

    return alpha

def _symmetric_block_third_central_moment(
    total: int,
    length: int,
    *,
    diagonal_sum: int | None = None,
    alpha: float = 1.0,
    binary_matrix: bool = False,
) -> float:
    """
    Third central moment of each row sum entry for a symmetric length x length block with given total and alpha Dirichlet-multinomial weight.

    Parameters
    ----------
    total : int
        Total sum of the block. Must be even.
    length : int
        Block is length x length.
    diagonal_sum : int or None, optional
        Sum of the diagonal elements. If None, no constraint is applied.
    alpha : float, optional
        Dirichlet-multinomial parameter for weighting the matrices in the sum. Defaults to 1.0.
    binary_matrix : bool, optional
        Whether the matrix is binary (0 or 1) instead of non-negative integer valued.

    Returns
    -------
    float
        Third central moment of each row sum entry
    """
    assert total % 2 == 0, "Total must be even for symmetric matrices."

    if not binary_matrix:  # Non-negative integer matrix
        if diagonal_sum is None:  # Unconstrained diagonal
            return (
                ((8 - 10 * length + length**2 + length**3) * total *
                  (alpha**2 * length**2 * (1 + length)**2 +
                   3 * alpha * length * (1 + length) * total + 2 * total**2)) /
                 (length**3 * (1 + length) * (2 + alpha * length + alpha * length**2) * (4 + alpha * length + alpha * length**2))
            )
        else: # Constrained diagonal
            return (
                (2 * diagonal_sum * (-1 + length)**2 * (diagonal_sum + alpha * length) * 
                (diagonal_sum + 2 * alpha * length) * (2 - 3 * length + length**2) * 
                (2 - alpha * length + alpha * length**2) * (4 - alpha * length + alpha * length**2) + 
                8 * (-3 + length) * (-2 + length) * (1 + alpha * length) * (2 + alpha * length) * 
                (-diagonal_sum + total) * (-diagonal_sum + alpha * (-1 + length) * length + total) * 
                (alpha * (-1 + length) * length + 2 * (-diagonal_sum + total)) - 
                6 * (-2 + length) * (1 + alpha * length) * (2 + alpha * length) * 
                (-4 - length + length**2) * (-diagonal_sum + total) * 
                (-diagonal_sum + alpha * (-1 + length) * length + total) * 
                (alpha * (-1 + length) * length + 2 * (-diagonal_sum + total)) + 
                (1 + alpha * length) * (2 + alpha * length) * 
                (8 + 6 * length - 5 * length**2 - 2 * length**3 + length**4) * 
                (-diagonal_sum + total) * (-diagonal_sum + alpha * (-1 + length) * length + total) * 
                (alpha * (-1 + length) * length + 2 * (-diagonal_sum + total))) / 
                (4 * (-1 + length)**2 * length**3 * (1 + alpha * length) * (2 + alpha * length) * 
                (1 + 0.5 * alpha * (-1 + length) * length) * (2 + 0.5 * alpha * (-1 + length) * length))
            )
    else:  # Binary matrix
        return (
            ((-4 + length) * (-length + length**2 - 2 * total) * (-length + length**2 - total) * total) /
            (length**3 * (-4 - 5 * length + length**3))
        )

def _asymmetric_block_third_central_moment(
    total: int,
    length: int,
    depth: int,
    *,
    column_sums: list[int] | None = None,
    alpha: float = 1.0,
    binary_matrix: bool = False,
) -> float:
    """
    Third central moment of each row sum entry for an asymmetric length x depth block with given total and alpha Dirichlet-multinomial weight.

    Parameters
    ----------
    total : int
        Total sum of the block.
    length : int
        Length of the block.
    depth : int
        Depth of the block.
    column_sums : list[int] or None, optional
        Sums of the columns. If None, no constraint is applied.
    alpha : float, optional
        Dirichlet-multinomial parameter for weighting the matrices in the sum. Defaults to 1.0.
    binary_matrix : bool, optional
        Whether the matrix is binary (0 or 1) instead of non-negative integer valued.

    Returns
    -------
    float
        Third central moment of each row sum entry.
    """

    if column_sums is not None:  # Column sums provided
        result = 0
        if not binary_matrix:
            for column_sum in column_sums:
                result += ((-2 + length) * (-1 + length) * column_sum * (alpha * length + column_sum) * (alpha * length + 2 * column_sum)) / (length**3 * (1 + alpha * length) * (2 + alpha * length))
        else:  # Binary matrix
            for column_sum in column_sums:
                result += ((length - 2 * column_sum) * (length - column_sum) * column_sum) / length**3
        return result
    else:  # No column sums provided
        if not binary_matrix:
            return ((-2 + length) * (-1 + length) * total * (alpha * depth * length + total) * (alpha * depth * length + 2 * total)) / (
                length**3 * (1 + alpha * depth * length) * (2 + alpha * depth * length)
            )
        else:  # Binary matrix
            return ((2 - 3 * length + length**2) * total * (depth**2 * length**2 - 3 * depth * length * total + 2 * total**2)) / (length**3 * (-2 + depth * length) * (-1 + depth * length))

def _variance_third_central_moment_to_alpha_plus_minus(
    variance: float,
    third_central_moment: float,
    total: int,
    length: int,
    allow_pseudo: bool = True,  # TODO: not yet used for the third-order matching
    verbose: bool = False,
) -> tuple[float, float]:
    """
    Convert variance and third central moment to Dirichlet-Multinomial parameters alpha_plus and alpha_minus.

    Parameters
    ----------
    variance : float
        Variance of the distribution.
    third_central_moment : float
        Third central moment of the distribution.
    total : int
        Total sum of the entries.
    length : int
        Length of the entries.

    Returns
    -------
    tuple of (float, float)
        alpha_plus, alpha_minus
    """
        # Use shorter variable names for readability
    v = variance
    m3 = third_central_moment
    
    # Common square root term
    sqrt_term = np.sqrt(
        length**8 * m3**2 + 
        8 * (-2 + length) * (-1 + length) * length**5 * m3 * total - 
        18 * (-2 + length) * (-1 + length) * length**5 * m3 * total**2 + 
        8 * (-2 + length) * (-1 + length) * length**5 * m3 * total**3 + 
        length**2 * (2 - 3 * length + length**2)**2 * total**4
    )
    
    # Alpha plus
    alpha_plus_numerator = (
        -3 * length**4 * m3 + 
        3 * (-2 + length) * (-1 + length) * length * total**2 + 
        sqrt_term
    )
    alpha_plus_denominator = (
        2 * length**5 * m3 - 
        2 * (-2 + length) * (-1 + length) * length**2 * total
    )
    alpha_plus = alpha_plus_numerator / alpha_plus_denominator
    
    # Alpha minus
    alpha_minus_numerator = (
        5 * length**2 * (1 - 5 * total) * total**3 - 
        (-1 + total) * total * sqrt_term + 
        length * total * (
            -sqrt_term + 
            total * (
                2 * total * (-1 + 5 * total) + sqrt_term
            )
        ) + 
        4 * length**6 * v * (m3 + 2 * v - 4 * total * v) + 
        length**4 * total * (
            5 * m3 - m3 * total + total**2 - 5 * total**3 + 
            12 * v - 24 * total * (1 + total) * v
        ) + 
        4 * length**3 * total * (
            total**2 * (-1 + 5 * total) - 2 * v + 
            4 * total * (1 + total) * v
        ) + 
        length**5 * (
            m3 * (-5 + total) * total + 
            4 * v * (-4 * v + total * (-1 + 2 * total * (1 + total) + 8 * v))
        )
    )
    alpha_minus_denominator = (
        2 * (-1 + length) * length**2 * total * (
            3 * length**3 * m3 - 
            (2 + length * (-3 + length + length**2 * m3)) * total + 
            3 * (-2 + length) * (-1 + length) * total**2
        ) - 
        4 * length**4 * (
            length**3 * m3 - 
            2 * (-2 + length) * (-1 + length) * total + 
            5 * (-2 + length) * (-1 + length) * total**2
        ) * v + 
        8 * (-2 + length) * length**6 * (-1 + 2 * total) * v**2
    )
    alpha_minus = alpha_minus_numerator / alpha_minus_denominator
    
    return alpha_plus, alpha_minus

def _alpha_symmetric_3(total: int, n: int, alpha: float = 1.0) -> tuple[float, float]:
    """
    Dirichlet-Multinomial parameters alpha_plus and alpha_minus for the third order moment matching estimate
    of the number of symmetric matrices.

    Parameters
    ----------
    total : int
        Matrix total (sum of all entries).
    n : int
        Matrix size (n, n).
    alpha : float, optional
        Dirichlet-multinomial parameter, defaults to 1.0.

    Returns
    -------
    tuple of (float, float)
        alpha_plus, alpha_minus
    """
    log_common_numerator = np.real(
        _log_sum_exp(
            [
                2 * _log_c(total)
                + _log_c(
                    4
                    + n
                    + (1 + n) * (4 + n * (11 + 4 * n)) * alpha
                    + n * (1 + n) ** 3 * (2 + n) * alpha**2
                ),
                _log_c(1 + n)
                + _log_c(total)
                + _log_c(
                    -4
                    + alpha
                    * (
                        -12
                        + n
                        * (
                            -17
                            - 11 * n
                            - (1 + n) * (7 + n * (4 + 3 * n)) * alpha
                            + n * (1 + n) ** 3 * alpha**2
                        )
                    )
                ),
                _log_c(1 + n)
                + 2 * _log_c(alpha)
                + _log_c(
                    8
                    + n
                    * (4 + alpha * (2 + n * (7 + 2 * n - (1 + n) * (4 + n) * alpha)))
                ),
            ]
        )
    )

    log_sqrt_term = np.real(
        0.5
        * (
            _log_c(-1 + alpha + n * alpha)
            + _log_c(total - (1 + n) * alpha)
            + _log_c(total + n * (1 + n) * alpha)
            + _log_c(
                -4
                - 4 * n
                + 4 * total
                + 3 * n * total
                + n * (1 + n) * (n * (-1 + total) + total) * alpha
            )
            + _log_c(
                4 * (-1 + total)
                + n
                * (
                    -4
                    + 5 * total
                    + (1 + n) * (-5 + 4 * total + n * (-4 + 5 * total)) * alpha
                    + n * (1 + n) ** 2 * (-2 + n * (-1 + total) + total) * alpha**2
                )
            )
        )
    )

    log_denominator = np.real(
        _log_sum_exp(
            [
                _log_c(8 * (1 + n) ** 2),
                _log_c(-2) + _log_c(1 + n) + _log_c(8 + 5 * n) + _log_c(total),
                _log_c(2 * (4 + n * (5 + 2 * n))) + 2 * _log_c(total),
                _log_c(n * (1 + n) * alpha)
                + _log_c(
                    2 * n * (1 + 2 * n)
                    - 3 * n * (3 + n) * total
                    + (4 + n * (3 + n)) * total**2
                    - 2 * (1 + total)
                ),
                2 * _log_c(n * (1 + n) * alpha)
                + _log_c(-3 + n * (-5 + total) + 5 * total),
                _log_c(2) + 3 * (_log_c(n) + _log_c(1 + n) + _log_c(alpha)),
            ]
        )
    )

    alpha_plus = np.real(
        np.exp(_log_sum_exp([log_common_numerator, log_sqrt_term]) - log_denominator)
    )
    alpha_minus = np.real(
        np.exp(
            _log_sum_exp([log_common_numerator, np.log(-1 + 0j) + log_sqrt_term])
            - log_denominator
        )
    )

    return alpha_plus, alpha_minus


def _symmetric_block_log_total_weight(
    total: int,
    length: int,
    *,
    diagonal_sum: int | None = None,
    alpha: float = 1.0,
    binary_matrix: bool = False,
) -> float:
    """
    Total weight over symmetric length x length blocks with given total and alpha Dirichlet-multinomial weight.

    Parameters
    ----------
    total : int
        Total sum of the block. Must be even.
    length : int
        Block is length x length.
    diagonal_sum : int or None, optional
        Sum of the diagonal elements. If None, no constraint is applied.
    alpha : float, optional
        Dirichlet-multinomial parameter for weighting the matrices in the sum. Defaults to 1.0.
    binary_matrix : bool, optional
        Whether the matrix is binary (0 or 1) instead of non-negative integer valued.

    Returns
    -------
    float
        Variance of each row sum entry
    """
    assert total % 2 == 0, "Total must be even for symmetric matrices."

    if binary_matrix:
        return _log_binom(length * (length - 1) / 2, total / 2) + total / 2 * np.log(
            alpha
        )
    if diagonal_sum is None:
        return _log_binom(
            total / 2 + alpha * length * (length + 1) / 2 - 1,
            alpha * length * (length + 1) / 2 - 1,
        )
    return _log_binom(
        diagonal_sum / 2 + alpha * length - 1, alpha * length - 1
    ) + _log_binom(
        (total - diagonal_sum) / 2 + alpha * length * (length - 1) / 2 - 1,
        alpha * length * (length - 1) / 2 - 1,
    )


def _asymmetric_block_log_total_weight(
    total: int,
    length: int,
    depth: int,
    *,
    column_sums: list[int] | None = None,
    alpha: float = 1.0,
    binary_matrix: bool = False,
) -> float:
    """
    Total weight over asymmetric length x depth blocks with given total and alpha Dirichlet-multinomial weight.

    Parameters
    ----------
    total : int
        Total sum of the block.
    length : int
        Length of the block.
    depth : int
        Depth of the block.
    column_sums : list[int] or None, optional
        Sums of the columns. If None, no constraint is applied.
    alpha : float, optional
        Dirichlet-multinomial parameter for weighting the matrices in the sum. Defaults to 1.0.
    binary_matrix : bool, optional
        Whether the matrix is binary (0 or 1) instead of non-negative integer valued.

    Returns
    -------
    float
        Variance of each row sum entry.
    """

    if column_sums is not None:  # Column sums provided
        if not binary_matrix:
            log_total = 0
            for column_sum in column_sums:
                log_total += _log_binom(
                    column_sum + length * alpha - 1, length * alpha - 1
                )
            return log_total
        # Binary matrix
        log_total = 0
        for column_sum in column_sums:
            log_total += _log_binom(length, column_sum) + column_sum * np.log(alpha)
        return log_total
    if not binary_matrix:
        return _log_binom(
            total + length * depth * alpha - 1, length * depth * alpha - 1
        )
    # Binary matrix
    return _log_binom(length * depth, total) + total * np.log(alpha)


def log_estimate(
    row_sums: list[int] | ArrayLike,
    column_sums: list[int] | None = None,
    *,
    binary_matrix: bool = False,
    diagonal_sum: int | None = None,
    index_partition: list[int] | None = None,
    block_sums: ArrayLike | None = None,
    block_diagonal_sums: ArrayLike | None = None,
    alpha: float = 1.0,
    force_second_order: bool = False,
    allow_pseudo: bool = False,
    verbose: bool = False,
) -> float:
    """
    Estimate the logarithm of the number of non-negative integer matrices with given margins.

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
        Defaults to None, meaning no block structure is imposed.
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
    force_second_order : bool, optional
        Whether to force the second-order moment matching even when higher order matching is available.
        Defaults to False.
    allow_pseudo : bool, optional
        Whether to allow pseudo-distributions for moment-matching in the estimation.
        Can improve typical performance at the cost of estimate stability. Defaults to False.
    verbose : bool, optional
        Whether to print details of calculation. Defaults to False.
    """

    # Check input validity
    _check_arguments(
        row_sums,
        column_sums=column_sums,
        binary_matrix=binary_matrix,
        diagonal_sum=diagonal_sum,
        index_partition=index_partition,
        block_sums=block_sums,
        block_diagonal_sums=block_diagonal_sums,
        alpha=alpha,
        force_second_order=force_second_order,
        allow_pseudo=allow_pseudo,
        verbose=verbose,
    )

    # Simplify input
    row_sums, column_sums, index_partition = _simplify_input(
        row_sums,
        column_sums=column_sums,
        binary_matrix=binary_matrix,
        index_partition=index_partition,
        verbose=verbose,
    )

    # Check for hardcoded cases
    hardcoded_result = _hardcoded_count_check(
        row_sums,
        column_sums=column_sums,
        binary_matrix=binary_matrix,
        diagonal_sum=diagonal_sum,
        index_partition=index_partition,
        block_sums=block_sums,
        block_diagonal_sums=block_diagonal_sums,
        alpha=alpha,
        verbose=verbose,
    )
    if hardcoded_result is not None:
        return hardcoded_result

    # Estimate the log count with moment matching techniques
    total: int = np.sum(row_sums)
    length = len(row_sums)

    # # Treat the special case(s) where we can apply a higher-order moment matching estimate
    # if (
    #     column_sums is None  # Symmetric matrix
    #     and not binary_matrix  # Non-negative integer matrix
    #     and diagonal_sum is None  # No diagonal constraint
    #     and block_sums is None  # No block sum constraints
    #     and not force_second_order  # Not forcing second-order moment matching
    # ):
    #     alpha_plus, alpha_minus = _alpha_symmetric_3(total, length, alpha=alpha)
    #     log_count_all = _log_binom(
    #         total / 2 + alpha * length * (length + 1) / 2 - 1,
    #         alpha * length * (length + 1) / 2 - 1,
    #     )
    #     log_P_1 = _log_P_dirichlet_multinomial(row_sums, alpha_plus)
    #     log_P_2 = _log_P_dirichlet_multinomial(row_sums, alpha_minus)
    #     return (
    #         log_count_all + _log_sum_exp([log_P_1, log_P_2]) - float(np.log(2))
    #     )  # Mean of the probabilities

    # Second order moment matching estimate
    # Analytically compute the log size of the larger superset of matrices
    log_count_all = None  # Placeholder for the log count of all matrices
    if column_sums is None:  # Symmetric matrix, even diagonal entries
        if block_sums is None:
            log_count_all = _symmetric_block_log_total_weight(
                total,
                length,
                diagonal_sum=diagonal_sum,
                alpha=alpha,
                binary_matrix=binary_matrix,
            )
        else:  # Block sums are present, sizes of the groups are given by the index_partition
            num_blocks = block_sums.shape[0]
            group_sizes = np.zeros(num_blocks, dtype=int)
            for block in index_partition:
                group_sizes[block] += 1  # index_partition is 0-indexed
            log_count_all = 0
            for r in range(num_blocks):
                if block_diagonal_sums is not None:
                    diagonal_sum = block_diagonal_sums[r]
                else:
                    diagonal_sum = None
                log_count_all += _symmetric_block_log_total_weight(
                    block_sums[r, r],
                    group_sizes[r],
                    diagonal_sum=diagonal_sum,
                    alpha=alpha,
                    binary_matrix=binary_matrix,
                )
                for c in range(r + 1, num_blocks):
                    log_count_all += _asymmetric_block_log_total_weight(
                        block_sums[r, c],
                        group_sizes[r],
                        group_sizes[c],
                        column_sums=None,
                        alpha=alpha,
                        binary_matrix=binary_matrix,
                    )
    else:  # Asymmetric matrix
        log_count_all = _asymmetric_block_log_total_weight(
            total,
            length,
            len(column_sums),
            column_sums=column_sums,
            alpha=alpha,
            binary_matrix=binary_matrix,
        )
    if verbose:
        logger.info(f"Log count of matrix superset: {log_count_all}")

    # Compute the variance(s) of the row sums under the superset distribution
    # Also compute the third central moments if not computing the second order
    variance = None
    variances = None
    third_central_moment = None
    third_central_moments = None
    if column_sums is None:  # Symmetric matrix
        if block_sums is None:
            variance = _symmetric_block_variance(
                total,
                length,
                diagonal_sum=diagonal_sum,
                alpha=alpha,
                binary_matrix=binary_matrix,
            )
            if not force_second_order:
                third_central_moment = _symmetric_block_third_central_moment(
                    total,
                    length,
                    diagonal_sum=diagonal_sum,
                    alpha=alpha,
                    binary_matrix=binary_matrix,
                )
        else:  # Block sum variances add (independent blocks). Can be different for each block
            variances = []
            third_central_moments = []
            for r in range(num_blocks):
                variance = 0
                third_central_moment = 0
                if block_diagonal_sums is not None:
                    diagonal_sum = block_diagonal_sums[r]
                else:
                    diagonal_sum = None
                for c in range(num_blocks):
                    if c == r:
                        variance += _symmetric_block_variance(
                            block_sums[r, r],
                            group_sizes[r],
                            diagonal_sum=diagonal_sum,
                            alpha=alpha,
                            binary_matrix=binary_matrix,
                        )
                        if not force_second_order:
                            third_central_moment += _symmetric_block_third_central_moment(
                                block_sums[r, r],
                                group_sizes[r],
                                diagonal_sum=diagonal_sum,
                                alpha=alpha,
                                binary_matrix=binary_matrix,
                            )
                    else:
                        variance += _asymmetric_block_variance(
                            block_sums[r, c],
                            group_sizes[r],
                            group_sizes[c],
                            column_sums=None,
                            alpha=alpha,
                            binary_matrix=binary_matrix,
                        )
                        if not force_second_order:
                            third_central_moment += _asymmetric_block_third_central_moment(
                                block_sums[r, c],
                                group_sizes[r],
                                group_sizes[c],
                                column_sums=None,
                                alpha=alpha,
                                binary_matrix=binary_matrix,
                            )
                variances.append(variance)
                third_central_moments.append(third_central_moment)
    else:  # Asymmetric matrix
        variance = _asymmetric_block_variance(
            total,
            length,
            len(column_sums),
            column_sums=column_sums,
            alpha=alpha,
            binary_matrix=binary_matrix,
        )
        third_central_moment = _asymmetric_block_third_central_moment(
            total,
            length,
            len(column_sums),
            column_sums=column_sums,
            alpha=alpha,
            binary_matrix=binary_matrix,
        )
    if verbose:
        if variances is not None:
            logger.info(f"Variances of row sums within blocks: {variances}")
        else:
            logger.info(f"Variance of row sums: {variance}")
        if not force_second_order:
            if third_central_moments is not None:
                logger.info(f"Third central moments of row sums within blocks: {third_central_moments}")
            else:
                logger.info(f"Third central moment of row sums: {third_central_moment}")

    # Compute the Dirichlet-multinomial parameter(s) alpha which share the found variances.
    # Then evaluate the log probability of the row sums under the Dirichlet-multinomial distribution with this alpha.
    # This is the moment-matching step.
    # If allow_pseudo is False, we will not allow negative alpha values.
    alpha_matched = None
    alphas_matched = None
    alpha_plus_matched = None
    alpha_pluses_matched = None
    alpha_minus_matched = None
    alpha_minuses_matched = None
    log_P = None
    if block_sums is None:
        if force_second_order:
            alpha_matched = _variance_to_alpha(
                variance,
                total,
                length,
                allow_pseudo=allow_pseudo,
                verbose=verbose,
            )
            log_P = _log_P_dirichlet_multinomial(row_sums, alpha_matched)
        else:
            alpha_plus_matched, alpha_minus_matched = _variance_third_central_moment_to_alpha_plus_minus(
                variance,
                third_central_moment,
                total,
                length,
                allow_pseudo=allow_pseudo,
                verbose=verbose,
            )
            log_P_1 = _log_P_dirichlet_multinomial(row_sums, alpha_plus_matched)
            log_P_2 = _log_P_dirichlet_multinomial(row_sums, alpha_minus_matched)
            log_P = _log_sum_exp([log_P_1, log_P_2]) - float(np.log(2))  # Mean of the probabilities
    else:  # Block sums are present, sizes of the groups are given by the index_partition
        log_P = 0
        for r in range(num_blocks):
            row_sums_in_block = []
            for i, index in enumerate(index_partition):
                if index == r:  # index_partition is 0-indexed
                    row_sums_in_block.append(row_sums[i])
            block_total = int(np.sum(block_sums[r]))  # Total of the row sums in group r
            block_length = int(group_sizes[r])
            if force_second_order:
                alpha_matched = _variance_to_alpha(
                    variances[r],
                    block_total,
                    block_length,
                    allow_pseudo=allow_pseudo,
                    verbose=verbose,
                )
                log_P += _log_P_dirichlet_multinomial(row_sums_in_block, alpha_matched)
            else:
                alpha_plus_matched, alpha_minus_matched = _variance_third_central_moment_to_alpha_plus_minus(
                    variances[r],
                    third_central_moments[r],
                    block_total,
                    block_length,
                    allow_pseudo=allow_pseudo,
                    verbose=verbose,
                )
                log_P_1 = _log_P_dirichlet_multinomial(row_sums_in_block, alpha_plus_matched)
                log_P_2 = _log_P_dirichlet_multinomial(row_sums_in_block, alpha_minus_matched)
                log_P += _log_sum_exp([log_P_1, log_P_2]) - float(np.log(2))
    if verbose:
        if alphas_matched is not None:
            logger.info(f"Matched alphas for blocks: {alphas_matched}")
        else:
            logger.info(f"Matched alpha: {alpha_matched}")
        logger.info(f"Log probability of row sums under Dirichlet-multinomial: {log_P}")


    # Return the final estimate
    return log_count_all + log_P
