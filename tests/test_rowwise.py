"""Tests for the row-by-row importance sampler (sample_rowwise)."""
from __future__ import annotations

import numpy as np
import pytest

import margin_matrices as mm
from margin_matrices.sample_rowwise import (
    _family_moments,
    _fit_mix3,
    _spread_moments_true,
    log_weights_symmetric_rowwise,
    sample_symmetric_rowwise,
)

# exact log counts from brute-force enumeration
EXACT = [
    ([2, 2, 2], 1.0, 1.6094379124341003),
    ([3, 3, 2, 2], 1.0, 3.2188758248682006),
    ([1, 1, 1, 1], 1.0, 1.0986122886681098),
    ([5, 1, 1, 3, 2, 2], 1.0, 5.552959584921617),
    ([4, 1, 3, 2, 2, 1, 3], 2.0, 13.088276981059717),
    ([3, 1, 2, 4, 2, 2], 0.5, 1.7850639269450415),
    ([6, 1, 1, 1, 1], 1.0, 2.302585092994046),
    ([4, 4, 4, 0, 2], 2.0, 8.471777327885755),
]


@pytest.mark.parametrize("scoring", ["dm", "mix3"])
@pytest.mark.parametrize(("k", "alpha", "exact"), EXACT)
def test_unbiased_against_exact(k, alpha, exact, scoring):
    lw = log_weights_symmetric_rowwise(k, alpha, 12345, scoring, 4000)
    w = np.exp(lw - lw.max())
    est = np.log(w.mean()) + lw.max()
    err = w.std() / np.sqrt(len(w)) / w.mean()
    assert abs(est - exact) <= 4 * err + 1e-9


def test_log_count_uses_rowwise_and_converges():
    k, alpha, exact = EXACT[3]
    est, err = mm.log_count(k, alpha=alpha, seed=1, error_target=0.005, max_samples=100000)
    assert err < 0.005
    assert abs(est - exact) < 4 * err + 1e-9
    est_legacy, err_legacy = mm.log_count(k, alpha=alpha, seed=1, sampler="legacy", error_target=0.01)
    assert abs(est - est_legacy) < 4 * np.hypot(err, err_legacy)


def test_samples_have_right_margins_and_distinct_seeds():
    k = [5, 3, 3, 2, 2, 1, 0, 4]
    draws = mm.samples(k, alpha=1.5, n_samples=50, importance_sample=True, seed=3)
    for A, entropy in draws:
        A = np.asarray(A)
        assert (A == A.T).all()
        assert (A.sum(axis=1) == k).all()
        assert (np.diag(A) % 2 == 0).all()
        assert np.isfinite(entropy)
    assert len({np.asarray(A).tobytes() for A, _ in draws}) > 1


def test_single_draw_entropy_matches_log_weight():
    k, alpha = [4, 3, 3, 2, 2], 0.7
    A, entropy = sample_symmetric_rowwise(k, alpha, 99, "mix3")
    lw = log_weights_symmetric_rowwise(k, alpha, 99, "mix3", 1)[0]
    from margin_matrices._util import _log_Dirichlet_multinomial_weight

    assert abs(lw - (entropy + _log_Dirichlet_multinomial_weight(A, alpha))) < 1e-9


def test_moments_and_fit_sanity():
    # E[T] of a DM vector: K (n-1)/n (K + n a)/(1 + n a)
    n, K, a = 7, 20, 0.8
    ET, ET2 = _family_moments(n, K, 1 / a)
    assert abs(ET - K * (n - 1) / n * (K + n * a) / (1 + n * a)) < 1e-9
    assert ET2 > ET**2
    # single row group: T = 0
    assert _spread_moments_true(1, 5, 1.0) == (0.0, 0.0)
    ET, ET2 = _spread_moments_true(30, 60, 1.0)
    betas, log_pi, branch = _fit_mix3(30, 120, ET, ET2)
    assert branch in (0, 1, 2)
    assert abs(sum(np.exp(log_pi)) - 1) < 1e-12
    assert min(betas) >= -1 / 119 - 1e-12


def test_invalid_arguments():
    with pytest.raises(ValueError):
        log_weights_symmetric_rowwise([1, 2], 1.0, 0, "mix3", 1)  # odd total
    with pytest.raises(ValueError):
        log_weights_symmetric_rowwise([1, 1], 1.0, 0, "bogus", 1)
    with pytest.raises(ValueError):
        mm.log_count([1, 1], sampler="bogus")
