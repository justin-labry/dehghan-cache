"""Utility-function sanity: U'(U'^-1(y)) ~= y for each utility class.

Verifies the derivative and its inverse are mutually consistent (status.md §9
verification routine). Uses the real instance methods (w_norm=0 so U' and U'^-1
use the same weight) with unit weight/size, on content index 1.
"""
import numpy as np
import pytest


def _roundtrip(policy, i, ys, rtol=1e-3):
    u = policy.utility_function
    for y in ys:
        x = u.compute_u_prime_inverse(i, y)   # U'^-1(y)
        y_back = u.compute_u_prime(i, x)       # U'(U'^-1(y))
        assert np.isclose(y_back, y, rtol=rtol, atol=1e-5), \
            f'{type(u).__name__}: U\'(U\'^-1({y}))={y_back}, x={x}'


@pytest.mark.parametrize('beta', [1.0, 2.0])
def test_beta_fairness_roundtrip(make_policy, beta):
    # x = (w/y)^(1/beta) must land in (0,1], so use y > w (=1).
    p = make_policy(utility_type='beta-fairness', utility_config={'beta': beta})
    _roundtrip(p, 1, ys=[1.2, 2.0, 5.0, 20.0])


def test_fifo_roundtrip(make_policy):
    p = make_policy(utility_type='fifo')      # pairing -> is_reset False
    _roundtrip(p, 1, ys=[0.2, 1.0, 3.0, 10.0])


def test_lru_roundtrip(make_policy):
    p = make_policy(utility_type='lru')       # pairing -> is_reset True
    _roundtrip(p, 1, ys=[0.2, 1.0, 3.0, 10.0])
