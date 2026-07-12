"""Shared pytest fixtures for dehghan_cache unit tests.

Constructs DehghanCachePolicy directly (no Ray runtime / no IcarusGym env needed)
from DEFAULT_CONFIG with per-test overrides.
"""
import copy
import os
import sys

import gymnasium as gym
import numpy as np
import pytest

# Make the repo root importable regardless of pytest's CWD.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from dehghan_cache.dehghan_cache_agent import DEFAULT_CONFIG  # noqa: E402
from dehghan_cache.dehghan_cache_policy import DehghanCachePolicy  # noqa: E402


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _spaces():
    # Mirrors IcarusGym TtlCache: obs shape (6,), action (ttl float, cache_size int).
    obs = gym.spaces.Box(low=0.0, high=np.inf, shape=(6,), dtype=np.float64)
    act = gym.spaces.Tuple((
        gym.spaces.Box(low=0.1, high=1e9, shape=(1,), dtype=np.float64),
        gym.spaces.Box(low=1, high=1e9, shape=(1,), dtype=np.int64),
    ))
    return obs, act


@pytest.fixture
def make_policy():
    """Factory: make_policy(**config_overrides) -> DehghanCachePolicy.

    Overrides deep-merge into DEFAULT_CONFIG, so nested dicts work, e.g.
    make_policy(utility_config={'beta': np.inf})."""
    def _factory(**overrides):
        config = _deep_merge(DEFAULT_CONFIG, overrides)
        obs, act = _spaces()
        return DehghanCachePolicy(obs, act, config)
    return _factory
