"""BUG-4: config validation/pairing must run from DehghanCachePolicy.__init__.

validate_config was never called, so enum typos and the fifo<->non-reset /
lru<->reset pairing were silently ignored. The validation now lives in
validate_policy_config and runs in the Policy constructor. The RLlib batch
forcing (rollout_fragment_length / train_batch_size = 1) must stay OUT of the
policy (status.md D6/BUG-4).
"""
import copy

import pytest

from dehghan_cache.dehghan_cache_agent import DEFAULT_CONFIG, validate_config


def test_init_normalizes_and_pairs(make_policy):
    p = make_policy(utility_type='FIFO', is_reset=True, alg_type='DUAL', c_type='BOGUS')
    assert p._utility_type == 'fifo'      # lowercased
    assert p._is_reset is False           # fifo <-> non-reset pairing enforced
    assert p._alg_type == 'dual'          # lowercased
    assert p._c_type == 'linear'          # invalid value -> default fallback


def test_lru_forces_reset(make_policy):
    p = make_policy(utility_type='lru', is_reset=False)
    assert p._is_reset is True            # lru <-> reset pairing enforced


def test_invalid_enums_fall_back(make_policy):
    p = make_policy(arrival_stats_type='nonsense',
                    arrival_stats_config={'estimate_type': 'nope'})
    assert p._arrival_stats_type == 'inter-arrival-time'
    assert p._arrival_stats_estimate_type == 'total-average'


def test_validate_config_still_forces_batch_settings():
    """The Algorithm-level entry point keeps forcing batch=1 (must NOT move to policy)."""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg['rollout_fragment_length'] = 99
    cfg['train_batch_size'] = 99
    validate_config(cfg)
    assert cfg['rollout_fragment_length'] == 1
    assert cfg['train_batch_size'] == 1
