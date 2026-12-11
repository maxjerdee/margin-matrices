from __future__ import annotations

import numpy as np
import pytest

from margin_matrices.count import log_count


def test_count_log_symmetric_matrices_no_constraints():
    sigma_error = 5  # Number of standard deviations to check within

    # 20,11,3
    test_margin = [20, 11, 3]
    (log_count_est, log_count_est_err) = log_count(test_margin)
    log_count_true = np.log(34)  # Found with brute force
    assert log_count_est == pytest.approx(
        log_count_true, abs=sigma_error * log_count_est_err
    )  # Chance that this just randomly fails

    (log_count_est, log_count_est_err) = log_count(
        test_margin, alpha=5
    )
    log_count_true = np.log(693809375)  # Found with brute force
    assert log_count_est == pytest.approx(
        log_count_true, abs=sigma_error * log_count_est_err
    )  # Chance that this just randomly fails

    # 3,3,3,3,2,2
    (log_count_est, log_count_est_err) = log_count(
        [3, 3, 3, 3, 2, 2]
    )
    log_count_true = np.log(1828)  # Found with brute force
    assert log_count_est == pytest.approx(
        log_count_true, abs=sigma_error * log_count_est_err
    )  # Chance that this just randomly fails

    (log_count_est, log_count_est_err) = log_count(
        [3, 3, 3, 3, 2, 2], alpha=5
    )
    log_count_true = np.log(431488250)  # Found with brute force
    assert log_count_est == pytest.approx(
        log_count_true, abs=sigma_error * log_count_est_err
    )  # Chance that this just randomly fails


def test_log_count_symmetric_matrices_diagonal_sum():
    sigma_error = 5  # Number of standard deviations to check within

    # 20,11,3
    (log_count_est, log_count_est_err) = log_count(
        [20, 11, 3], diagonal_sum=20
    )
    log_count_true = np.log(3)  # Found with brute force
    assert log_count_est == pytest.approx(
        log_count_true, abs=sigma_error * log_count_est_err
    )  # Chance that this just randomly fails

    (log_count_est, log_count_est_err) = log_count(
        [20, 11, 3], diagonal_sum=20, alpha=5
    )
    log_count_true = np.log(104816250)  # Found with brute force
    assert log_count_est == pytest.approx(
        log_count_true, abs=sigma_error * log_count_est_err
    )  # Chance that this just randomly fails

    # 3,3,3,3,2,2
    test_margin = [3, 3, 3, 3, 2, 2]
    (log_count_est, log_count_est_err) = log_count(
        test_margin, diagonal_sum=10
    )
    log_count_true = np.log(16)  # Found with brute force
    assert log_count_est == pytest.approx(
        log_count_true, abs=sigma_error * log_count_est_err
    )  # Chance that this just randomly fails

    (log_count_est, log_count_est_err) = log_count(
        test_margin, alpha=5, diagonal_sum=10
    )
    log_count_true = np.log(6250000)  # Found with brute force
    assert log_count_est == pytest.approx(
        log_count_true, abs=sigma_error * log_count_est_err
    )  # Chance that this just randomly fails


def test_log_count_symmetric_binary_matrices():
    sigma_error = 5  # Number of standard deviations to check within

    # 4, 2, 2, 2, 2, 1, 1
    test_margin = [4, 2, 2, 2, 2, 1, 1]
    (log_count_est, log_count_est_err) = log_count(
        test_margin, binary_matrix=True
    )
    log_count_true = np.log(75)  # Found with brute force
    assert log_count_est == pytest.approx(
        log_count_true, abs=sigma_error * log_count_est_err
    )  # Chance that this just randomly fails

    # 4, 3, 3, 2, 2, 1, 1, 0
    test_margin = [4, 3, 3, 2, 2, 1, 1, 0]
    (log_count_est, log_count_est_err) = log_count(
        test_margin, binary_matrix=True
    )
    log_count_true = np.log(65)  # Found with brute force
    assert log_count_est == pytest.approx(
        log_count_true, abs=sigma_error * log_count_est_err
    )  # Chance that this just randomly fails


def test_hardcoded_cases_include_alpha_weight():
    import numpy as np
    from math import lgamma

    from margin_matrices import log_count, log_estimate

    # all row sums 1: (n-1)!! perfect matchings, each of weight alpha^(n/2)
    n, a = 6, 0.5
    exact = np.log(15) + 3 * np.log(a)
    assert log_count([1] * n, alpha=a)[0] == pytest.approx(exact)
    assert log_estimate([1] * n, alpha=a) == pytest.approx(exact)
    assert log_count([1] * n, diagonal_sum=2)[0] == -np.inf
    # diagonal_sum == total: unique diagonal matrix, weight prod C(k/2 + a - 1, a - 1)
    k, a = [4, 2, 2], 2.0
    w = sum(lgamma(x / 2 + a) - lgamma(a) - lgamma(x / 2 + 1) for x in k)
    assert log_estimate(k, diagonal_sum=8, alpha=a) == pytest.approx(w)
