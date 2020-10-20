# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

import logging
import numpy as np

from dehghan_cache.from_contribs.util import inheritdoc
from dehghan_cache.evaluation.dehghan_cache_callbacks import DehghanCacheCallbacks
from ray.rllib.env import BaseEnv
from ray.rllib.evaluation import MultiAgentEpisode, RolloutWorker
from ray.rllib.policy import Policy
from typing import Dict


logger = logging.getLogger(__name__)


class PerfTestCallbacks(DehghanCacheCallbacks):
    DEFAULT_CONFIG = {
        'hit_prob_update_rate': 0.01,                   # Hit probability update rate of callbacks
        'result_output_file_name': 'perf_test_results'  # Result output file name of callbacks
    }

    @inheritdoc(DehghanCacheCallbacks)
    def __init__(self, legacy_callbacks_dict: Dict[str, callable] = None):
        super().__init__(legacy_callbacks_dict)
        self._hit_probabilities = None
        self._result_output_file_name = None
        self._hit_prob_update_rate = None

    @inheritdoc(DehghanCacheCallbacks)
    def on_episode_start(self, worker: RolloutWorker, base_env: BaseEnv, policies: Dict[str, Policy],
                         episode: MultiAgentEpisode, **kwargs):
        super().on_episode_start(worker, base_env, policies, episode)
        self._hit_prob_update_rate = self._policy.config['perf_test_callbacks_config']['hit_prob_update_rate']
        self._result_output_file_name = self._policy.config['perf_test_callbacks_config']['result_output_file_name']
        self._hit_probabilities = np.zeros(self._policy.n, dtype=np.float)

    @inheritdoc(DehghanCacheCallbacks)
    def on_episode_step(self, worker: RolloutWorker, base_env: BaseEnv, episode: MultiAgentEpisode, **kwargs):
        last_obs = episode.last_observation_for()
        i = int(last_obs[1])
        hit = last_obs[2]
        h = self._hit_probabilities[i]
        h_ = 1. if hit else 0.
        r = self._hit_prob_update_rate
        h = (1. - r) * h + r * h_
        self._hit_probabilities[i] = h

    @inheritdoc(DehghanCacheCallbacks)
    def on_episode_end(self, worker: RolloutWorker, base_env: BaseEnv, policies: Dict[str, Policy],
                       episode: MultiAgentEpisode, **kwargs):
        xs = np.array(range(0, self._policy.n), dtype=np.int)
        np.savez(self._result_output_file_name, x=xs, y=self._hit_probabilities)
