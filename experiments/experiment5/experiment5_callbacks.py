# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

import dehghan_cache.utility_functions as uf
import logging
import numpy as np

from dehghan_cache.cost_function import compute_c
from dehghan_cache.from_contribs.util import inheritdoc
from dehghan_cache.evaluation.dehghan_cache_callbacks import DehghanCacheCallbacks
from ray.rllib.env import BaseEnv
from ray.rllib.evaluation import MultiAgentEpisode, RolloutWorker
from ray.rllib.policy import Policy
from typing import Dict


logger = logging.getLogger(__name__)


class Experiment5Callbacks(DehghanCacheCallbacks):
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
        self._weights = None
        self._sizes = None
        self._lambdas = None
        self._total_env_time = None
        self._episode_measurement_begin = None
        self._result_output_file_name = None
        self._utility_type = None
        self._beta = None
        self._c_type = None
        self._c_coeff = None
        self._w_preprocess_type = None
        self._epsilon = None

    @inheritdoc(DehghanCacheCallbacks)
    def on_episode_start(self, worker: RolloutWorker, base_env: BaseEnv, policies: Dict[str, Policy],
                         episode: MultiAgentEpisode, **kwargs):
        super().on_episode_start(worker, base_env, policies, episode)
        """
        if self._episode_seq_num == 0:
            self._request_nums = np.zeros(shape=self._policy.n, dtype=np.int)
            self._hit_nums = np.zeros(shape=self._policy.n, dtype=np.int)
            self._weights = np.zeros(shape=self._policy.n, dtype=np.float)
            self._sizes = np.zeros(shape=self._policy.n, dtype=np.float)
            self._lambdas = np.zeros(shape=self._policy.n, dtype=np.float)
            self._total_env_time = 0.
        """
        self._request_nums = np.zeros(shape=self._policy.n, dtype=np.int)
        self._hit_nums = np.zeros(shape=self._policy.n, dtype=np.int)
        self._weights = np.zeros(shape=self._policy.n, dtype=np.float)
        self._sizes = np.zeros(shape=self._policy.n, dtype=np.float)
        self._lambdas = np.zeros(shape=self._policy.n, dtype=np.float)
        self._total_env_time = 0.
        self._episode_measurement_begin = self._policy.config['callbacks_config']['episode_measurement_begin']
        self._result_output_file_name = self._policy.config['callbacks_config']['result_output_file_name']
        self._utility_type = self._policy.config['utility_type']
        self._beta = self._policy.config['utility_config']['beta']
        self._c_type = self._policy.config['c_type']
        self._c_coeff = self._policy.config['c_coeff']
        self._w_preprocess_type = self._policy.config['w_preprocess_type']
        self._epsilon = self._policy.config['epsilon']

    @inheritdoc(DehghanCacheCallbacks)
    def on_episode_step(self, worker: RolloutWorker, base_env: BaseEnv, episode: MultiAgentEpisode, **kwargs):
        if self._episode_seq_num >= self._episode_measurement_begin:
            last_obs = episode.last_observation_for()
            env_time = last_obs[0]
            i = int(last_obs[1])
            w = last_obs[2]
            s = last_obs[3]
            hit = last_obs[5]
            self._request_nums[i] += 1
            if hit:
                self._hit_nums[i] += 1
            self._weights[i] = w
            self._sizes[i] = s
            self._lambdas[i] = float(self._request_nums[i]) / (self._total_env_time + env_time)

    @inheritdoc(DehghanCacheCallbacks)
    def on_episode_end(self, worker: RolloutWorker, base_env: BaseEnv, policies: Dict[str, Policy],
                       episode: MultiAgentEpisode, **kwargs):
        last_obs = episode.last_observation_for()
        last_info = episode.last_info_for()
        env_time = last_obs[0]
        if self._episode_seq_num >= self._episode_measurement_begin:
            is_ = np.array(range(1, self._policy.n), dtype=np.int)
            hs = np.array([float(self._hit_nums[i]) / float(self._request_nums[i])
                           if self._request_nums[i] > 0 else 0. for i in range(0, self._policy.n)])
            if self._w_preprocess_type == 'lambda-as-w':
                ws = self._lambdas
            elif self._w_preprocess_type == 'lambda-weighted':
                ws = np.array([self._lambdas[i] * self._weights[i] for i in range(0, self._policy.n)])
            else:
                ws = self._weights
            b = last_info['cache_size']
            obj_value, util_value, cache_cost_value = self._compute_obj_(ws, self._policy.ss, hs, self._policy.n, b,
                                                                         c_type=self._c_type, c_coeff=self._c_coeff,
                                                                         epsilon=self._epsilon)
            logger.info('Objective: {} / utility: {} / cache cost: {}'.format(obj_value, util_value, cache_cost_value))
            # np.savez(self._result_output_file_name, is_=is_, hit_probs=hs)
        self._episode_seq_num += 1
        self._total_env_time += env_time
        logger.info('alpha: {}'.format((self._policy._alpha)))

    def _compute_obj_(self, ws: np.ndarray, ss: np.ndarray, hs: np.ndarray, n: int, b: float, xi: float = 0.,
                      c_type: str = 'linear', c_coeff: float = 0.01, epsilon: float = 10e-6):
        if self._utility_type == 'lru':
            sum_u = sum([uf.LruUtilityFunction.compute_u_(ws[i], ss[i], hs[i], epsilon) for i in range(0, n)])
        elif self._utility_type == 'fifo':
            sum_u = sum([uf.FifoUtilityFunction.compute_u_(ws[i], ss[i], hs[i], epsilon) for i in range(0, n)])
        else:
            sum_u = sum([uf.BetaFairnessUtilityFunction.compute_u_(ws[i], hs[i], self._beta, epsilon)
                         for i in range(0, n)])
        c = compute_c(c_type, c_coeff, b)
        return sum_u - xi * c, sum_u, c