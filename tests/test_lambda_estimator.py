"""BUG-1: timestamp-based online lambda estimator (_update_arrival_stats).

The environment reports remaining_ttl = 0.0 on a miss (never negative), so the
old `tau = t_i - r` formula injected a meaningless sample on every miss. The fix
estimates inter-arrival time from request timestamps (_last_arrival_times),
skipping the first observation of each content/episode.
"""
import numpy as np
import pytest


def _make(make_policy, estimate_type='total-average'):
    return make_policy(arrival_stats_type='inter-arrival-time',
                       arrival_stats_config={'estimate_type': estimate_type})


def _feed_poisson(p, i, lam, n_arrivals, seed=12345):
    """Feed a Poisson(lam) arrival stream (exponential inter-arrivals) for content i."""
    rng = np.random.default_rng(seed)
    inter = rng.exponential(scale=1.0 / lam, size=n_arrivals)
    t = 0.0
    for dt in inter:
        t += float(dt)
        p._update_arrival_stats(t, i, 0.0)  # r=0.0 mimics an env miss; must be ignored
    return t


def test_total_average_converges_to_inv_lambda(make_policy):
    """DoD: total-average tau_hat -> 1/lambda, so estimate_lambda -> lambda."""
    lam = 2.0
    p = _make(make_policy)
    i = 1
    _feed_poisson(p, i, lam, 20000)
    tau_hat = p._taus[i]
    assert abs(tau_hat - 1.0 / lam) < 0.02, f'tau_hat={tau_hat}, expected ~{1.0/lam}'
    lam_hat = p._estimate_lambda(i)
    assert abs(lam_hat - lam) < 0.1, f'lam_hat={lam_hat}, expected ~{lam}'


def test_first_sample_skipped(make_policy):
    p = _make(make_policy)
    i = 1
    p._update_arrival_stats(0.5, i, 0.0)   # first observation -> no valid sample yet
    assert p._arrival_nums[i] == 0
    assert p._taus[i] == 0.0
    p._update_arrival_stats(1.0, i, 0.0)   # second observation -> one sample (tau=0.5)
    assert p._arrival_nums[i] == 1
    assert abs(p._taus[i] - 0.5) < 1e-9


def test_miss_does_not_corrupt_estimate(make_policy):
    """Old bug: tau = t_i - r used the TTL (t_i) as a sample on a miss (r=0)."""
    p = _make(make_policy)
    i = 1
    p._ts[i] = 999.0                        # large TTL the old code would have sampled
    p._update_arrival_stats(0.0, i, 0.0)
    p._update_arrival_stats(0.25, i, 0.0)  # true inter-arrival = 0.25
    assert abs(p._taus[i] - 0.25) < 1e-9   # not 999


def test_episode_reset_skips_boundary(make_policy):
    p = _make(make_policy)
    i = 1
    p._update_arrival_stats(1.0, i, 0.0)   # first obs (skipped)
    p._update_arrival_stats(2.0, i, 0.0)   # sample tau=1.0
    assert p._arrival_nums[i] == 1
    p._prev_env_time = 5.0                  # pretend we are mid-episode at t=5
    p._update_arrival_stats(0.1, i, 0.0)   # env_time drops -> episode reset; obs skipped
    assert p._arrival_nums[i] == 1         # boundary did not create a bogus sample
    p._update_arrival_stats(0.6, i, 0.0)   # tau=0.5
    assert p._arrival_nums[i] == 2


@pytest.mark.parametrize('estimate_type', ['moving-average', 'unbiased-sampling'])
def test_other_estimate_types_use_timestamps(make_policy, estimate_type):
    """moving-average and unbiased-sampling must also see real inter-arrival times."""
    p = _make(make_policy, estimate_type=estimate_type)
    i = 1
    p._update_arrival_stats(0.0, i, 0.0)   # skipped
    p._update_arrival_stats(0.3, i, 0.0)   # tau=0.3
    assert p._taus[i] > 0.0
    if estimate_type == 'unbiased-sampling':
        assert abs(p._taus[i] - 0.3) < 1e-9  # last single sample
