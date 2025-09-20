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


class Experiment0Callbacks(DehghanCacheCallbacks):
    DEFAULT_CONFIG = {
        'episode_measurement_begin': 1,         # Episode number to begin performance measurement
        'result_output_file_name': 'results'    # Result output file name of callbacks
    }

    @inheritdoc(DehghanCacheCallbacks)
    def __init__(self, legacy_callbacks_dict: Dict[str, callable] = None):
        super().__init__(legacy_callbacks_dict)
        self._episode_seq_num = 0
        self._request_nums = None
        self._hit_nums = None
        self._episode_measurement_begin = None
        self._result_output_file_name = None

    @inheritdoc(DehghanCacheCallbacks)
    def on_episode_start(self, worker: RolloutWorker, base_env: BaseEnv, policies: Dict[str, Policy],
                         episode: MultiAgentEpisode, **kwargs):
        super().on_episode_start(worker, base_env, policies, episode)
        if self._episode_seq_num == 0:
            self._request_nums = np.zeros(shape=self._policy.n, dtype=np.int32)
            self._hit_nums = np.zeros(shape=self._policy.n, dtype=np.int32)
        self._episode_measurement_begin = self._policy.config['callbacks_config']['episode_measurement_begin']
        self._result_output_file_name = self._policy.config['callbacks_config']['result_output_file_name']

    @inheritdoc(DehghanCacheCallbacks)
    def on_episode_step(self, worker: RolloutWorker, base_env: BaseEnv, episode: MultiAgentEpisode, **kwargs):
        if self._episode_seq_num >= self._episode_measurement_begin:
            # Handle different RLLib versions - try different methods to get last observation
            try:
                last_obs = episode.last_observation_for()
            except AttributeError:
                # For newer RLLib versions, try alternative methods
                try:
                    last_obs = episode.last_observation()
                except AttributeError:
                    # If both methods fail, try to get from episode data
                    try:
                        last_obs = episode.observations[-1] if hasattr(episode, 'observations') and episode.observations else None
                    except:
                        last_obs = None
            
            if last_obs is not None:
                i = int(last_obs[1])
                hit = last_obs[5]
                self._request_nums[i] += 1
                if hit:
                    self._hit_nums[i] += 1

    @inheritdoc(DehghanCacheCallbacks)
    def on_episode_end(self, worker: RolloutWorker, base_env: BaseEnv, policies: Dict[str, Policy],
                       episode: MultiAgentEpisode, **kwargs):
        if self._episode_seq_num >= self._episode_measurement_begin:
            is_ = np.array(range(1, self._policy.n), dtype=np.int32)
            hit_probs = np.array([float(self._hit_nums[i]) / float(self._request_nums[i])
                                  if self._request_nums[i] > 0 else 0. for i in range(1, self._policy.n)])
            np.savez(self._result_output_file_name, is_=is_, hit_probs=hit_probs)
        self._episode_seq_num += 1
        logger.info('alpha: {}'.format((self._policy._alpha)))
