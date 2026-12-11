# Small helper functions
from __future__ import annotations

from math import lgamma

import numpy as np
from numpy.typing import ArrayLike

EPSILON = 0.0000001


def _log_c(x: float) -> np.complex64:
    """Version of logarithm that complexifies arguments to deal with negative numbers

    :param x: float
    :type x: float
    :return: log(x)
    :rtype: np.complex64
    """
    return np.log(x + 0j)


def _lgamma_c(n: float) -> np.complex64:
    """Logarithm of the gamma function, can return complex values to report a negative result.

    :param n: float
    :type n: float
    :return: log(gamma(n))
    :rtype: float | np.complex64
    """
    if n < 1 / 2:
        return np.log(np.pi) - _log_c(np.sin(np.pi * n)) - lgamma(1 - n) + 0j
    return lgamma(n) + 0j


def _log_factorial(n: float) -> float:
    """Logarithm of factorial of n

    :param n: float
    :type n: float
    :return: log(n!)
    :rtype: float
    """
    return lgamma(n + 1)


def _log_factorial_c(n: float) -> np.complex64:
    """Logarithm of factorial of n, can return complex values to report a negative result.

    :param n: float
    :type n: float
    :return: log(n!)
    :rtype: np.complex64
    """
    return _lgamma_c(n + 1)


def _log_factorial2(n: float) -> float:
    """Logarithm of double factorial of n, for integer k, (2k)!! = k!2^k, (2k-1)!! = (2 k)!/(2^k k!)

    :param n: float
    :type n: float
    :return: log(n!!)
    :rtype: float
    """
    if n % 2 == 0:
        k = n / 2
        return _log_factorial(k) + k * float(np.log(2))
    k = (n + 1) / 2
    return _log_factorial(2 * k) - _log_factorial(k) - k * float(np.log(2))


def _log_binom(n: float, m: float) -> float:
    """Logarithm of binomial coefficient binomial(n,m)

    :param n: float
    :type n: float
    :param m: float
    :type m: float
    :return: log(binomial(n,m))
    :rtype: float
    """
    return _log_factorial(n) - _log_factorial(m) - _log_factorial(n - m)


def _log_binom_c(n: float, m: float) -> np.complex64:
    """Logarithm of binomial coefficient binomial(n,m), can return complex values to report a negative result.

    :param n: float
    :type n: float
    :param m: float
    :type m: float
    :return: log(binomial(n,m))
    :rtype: np.complex64
    """
    # Need to add EPSILON to handle negative integer arguments in the log_factorial_c function, as these poles will cancel out.
    return (
        _log_factorial_c(n + EPSILON)
        - _log_factorial_c(m + EPSILON)
        - _log_factorial_c(n - m + EPSILON)
    )


def _log_sum_exp(x: ArrayLike) -> float | np.complex64:
    """Overflow protected log(sum(exp(x))) of an array x.

    :param x: Array to be summed
    :type x: np.ndarray[np.float_, np.dtype[np.float_]]
    :return: log(sum(exp(x)))
    :rtype: float | np.complex64
    """
    x = np.array(x)
    a: np.float64 | np.complex64 = np.max(x)
    return a + np.log(np.sum(np.exp(x - a)))


def _log_Dirichlet_multinomial_weight(A: ArrayLike, alpha: float) -> float:
    """Logarithm of the weight of a matrix A under the Dirichlet-multinomial distribution with parameter alpha

    :param A: Matrix
    :type A: ArrayLike
    :param alpha: Dirichlet-multinomial parameter
    :type alpha: float
    :return: log(weight)
    :rtype: float
    """
    result = 0.0
    for i in range(A.shape[0]):
        for j in range(i + 1, A.shape[1]):
            result += _log_binom(A[i, j] + alpha - 1, alpha - 1)
        result += _log_binom(A[i, i] / 2 + alpha - 1, alpha - 1)

    return result


def _log_P_dirichlet_multinomial(v: ArrayLike, alpha: float) -> float:
    """
    Compute the log probability of a vector under the Dirichlet-multinomial distribution.
    Returns the absolute value of the result, which can be important if the provided alpha is negative.

    Parameters
    ----------
    v : ArrayLike
        The vector to compute the log probability for.
    alpha : float
        The Dirichlet-multinomial concentration parameter.

    Returns
    -------
    float
        The log probability of the vector under the Dirichlet-multinomial distribution.
    """
    if alpha <= 0:
        log_p = -_log_binom_c(np.sum(v) + len(v) * alpha - 1, len(v) * alpha - 1)
        for k in v:
            log_p += _log_binom_c(k + alpha - 1, alpha - 1)
        # Check if this is a singularity in alpha by slightly perturbing alpha
        # TODO: Instead analytically check when there should be an alpha pole
        alpha_perturbed = alpha + EPSILON
        log_p_perturbed = -_log_binom_c(
            np.sum(v) + len(v) * alpha_perturbed - 1, len(v) * alpha_perturbed - 1
        )
        for k in v:
            log_p_perturbed += _log_binom_c(
                k + alpha_perturbed - 1, alpha_perturbed - 1
            )
        if np.isclose(log_p, log_p_perturbed, atol=EPSILON * 100):
            return (
                log_p.real
            )  # Real part only, effectively taking the absolute value of the estimate
        # Return the multinomial approximation
        log_p = -np.sum(v) * np.log(len(v))
        log_p += _log_factorial(np.sum(v))
        for k in v:
            log_p -= _log_factorial(k)
        return log_p
    if alpha > 10000000:  # Infinite alpha gives the symmetric multinomial distribution
        log_p = -np.sum(v) * np.log(len(v))
        log_p += _log_factorial(np.sum(v))
        for k in v:
            log_p -= _log_factorial(k)
        return log_p
    log_p = -_log_binom(np.sum(v) + len(v) * alpha - 1, len(v) * alpha - 1)
    for k in v:
        log_p += _log_binom(k + alpha - 1, alpha - 1)
    return log_p


def _erdos_gallai_check(row_sums: np.array) -> bool:
    """Check if a row_sums sequence is graphical using the Erdos-Gallai theorem

    :param row_sums: Sequence of non-negative integers
    :type row_sums: np.array
    :return: Whether the sequence is graphical
    :rtype: bool
    """
    if (
        np.sum(row_sums) % 2 == 1
        or np.any(row_sums < 0)
        or np.any(row_sums > len(row_sums) - 1)
    ):
        return False
    row_sums = -np.sort(-row_sums)
    for l_val in range(1, len(row_sums) + 1):
        left: int = np.sum(row_sums[:l_val])
        right: int = l_val * (l_val - 1)
        for _ in range(l_val, len(row_sums)):
            right += min(l_val, row_sums[_])
        if left > right:
            return False
    return True


def _gale_ryser_check(row_sums: np.array, column_sums: np.array) -> bool:
    """Check if a sequence of row sums and column sums is graphical using the Gale-Ryser theorem

    :param row_sums: Sequence of non-negative integers representing row sums
    :type row_sums: np.array
    :param column_sums: Sequence of non-negative integers representing column sums
    :type column_sums: np.array
    :return: Whether the sequence is graphical
    :rtype: bool
    """
    if np.sum(row_sums) != np.sum(column_sums):
        return False
    if np.any(row_sums < 0) or np.any(column_sums < 0):
        return False
    row_sums = -np.sort(-row_sums)  # Sort descending
    for k in range(1, len(row_sums) + 1):
        left = np.sum(row_sums[:k])
        right = 0
        for col in column_sums:
            right += min(col, k)
        if left > right:
            return False
    return True


def _sample_DM_vector(
    total: int, length: int, alpha: float = 1, seed: int | None = None
) -> np.ndarray:
    """Sample a vector from the symmetric Dirichlet-multinomial distribution.

    Parameters
    ----------
    total : int
        The total sum of the vector.
    length : int
        The length of the vector.
    alpha : float, optional
        The Dirichlet-multinomial concentration parameter. Defaults to 1.
    seed : int, optional
        Seed for the random number generator, defaults to None.

    Returns
    -------
    np.ndarray
        A sampled vector from the Dirichlet-multinomial distribution.
    """
    if total < 0 or length <= 0 or alpha <= 0:
        raise ValueError(
            "Total and alpha must be non-negative and length must be positive."
        )

    rng = np.random.default_rng(seed)
    if total == 0:
        return np.zeros(length, dtype=np.int64)

    return rng.multinomial(total, rng.dirichlet([alpha] * length))
