# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

import logging

from dehghan_cache.cost_function import compute_c
from dehghan_cache.from_contribs.util import inheritdoc
from ray.rllib.agents.callbacks import DefaultCallbacks
from ray.rllib.env import BaseEnv
from ray.rllib.evaluation import MultiAgentEpisode, RolloutWorker
from ray.rllib.policy import Policy
from typing import Dict


logger = logging.getLogger(__name__)


class DehghanCacheCallbacks(DefaultCallbacks):
    @inheritdoc(DefaultCallbacks)
    def __init__(self, legacy_callbacks_dict: Dict[str, callable] = None):
        super().__init__(legacy_callbacks_dict)
        self._policy = None
        self._c_type = None
        self._c_coeff = None

    @inheritdoc(DefaultCallbacks)
    def on_episode_start(self, worker: RolloutWorker, base_env: BaseEnv, policies: Dict[str, Policy],
                         episode: MultiAgentEpisode, **kwargs):
        self._policy = policies['default_policy']
        self._c_type = self._policy.config['c_type']
        self._c_coeff = self._policy.config['c_coeff']

    def _compute_obj(self, hs: dict, n: int, b: float):
        """Computes an objective value defined in our research

        :param hs: Dictionary of (i, h) where i is content ID and h is its corresponding hit probability
        :param n: Number of contents
        :param b: Cache size
        :return: Objective value defined in our research
        """

        xi = self._xi
        # sum_u = sum([self._policy.utility_function.compute_u(i, h) for i, h in hs.items()])
        hs_ = [hs[i] if hs.get(i, None) else 0. for i in range(0, n)]
        sum_u = sum([self._policy.utility_function.compute_u(i, hs_[i]) for i in range(0, n)])
        c = compute_c(self._c_type, self._c_coeff, b)
        return sum_u - xi * c, sum_u, c
