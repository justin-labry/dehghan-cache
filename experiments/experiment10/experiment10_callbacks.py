# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

import dehghan_cache.utility_functions as uf
import logging
import numpy as np

from dehghan_cache.cost_function import compute_c
from dehghan_cache.evaluation.dehghan_cache_callbacks import DehghanCacheCallbacks
from dehghan_cache.from_contribs.util import inheritdoc
from experiments.evaluation.influxdb_collector import InfluxDBCollector
from ray.rllib.env import BaseEnv
from ray.rllib.evaluation import MultiAgentEpisode, RolloutWorker
from ray.rllib.policy import Policy
from typing import Dict

logger = logging.getLogger(__name__)


class Experiment10Callbacks(DehghanCacheCallbacks):
    DEFAULT_CONFIG = {
        # Importance weight for cache cost in performance objective compared to utility
        'xi': 1.,

        'perf_measure_interval': 1.,    # Performance measurement interval
        'epsilon': 1e-6,                # Small instead-of-zero value used for avoiding divide-by-zero error
        'use_influxdb_log': False,      # Whether to log experimental results to InfluxDB
        'influxdb_log_config': {        # Configs for InfluxDB logging
            'host': 'localhost',
            'port': '8086',
            'username': 'default_user',
            'password': 'default_pwd',
            'database': 'default_simu_result',
            'virtual_simu_start_time': '2020/01/01-00:00:00',
        },
        'algorithm': 'dehghan',
        'result_output_file_name': 'results',  # Result output file name of callbacks
        'ws_groups': None,
        'optimal_objectives': None,
        'baseline_objectives': None,
        'acc_stats_renewal_times': [np.inf],
        'optimal_obj': None
    }

    @inheritdoc(DehghanCacheCallbacks)
    def __init__(self, legacy_callbacks_dict: Dict[str, callable] = None):
        super().__init__(legacy_callbacks_dict)
        self._xi = None
        self._perf_measure_interval = None
        self._use_influxdb_log = False
        self._influxdb_collector = None
        self._influxdb_collect_cnt = 0
        self._prev_env_time = None
        self._weights = None
        self._sizes = None
        self._popularities = None
        self._hits = None
        self._acc_popularities = None
        self._acc_hits = None
        self._episode_step_cnt = None
        self._algorithm = None
        self._utility_type = None
        self._beta = None
        self._b = None
        self._c_type = None
        self._c_coeff = None
        self._w_preprocess_type = None
        self._epsilon = None
        self._ws_groups = None
        self._ref_objs = None
        self._acc_stats_renewal_times = None
        self._last_stats_renewal_time = None
        self._mean_objs = None
        self._optimal_objectives = None
        self._baseline_objectives = None
        self._moving_avg_obj_rate = None
        self._optimal_objectives_ = None
        self._baseline_objectives_ = None
        self._new_workload = None
        self._optimal_obj = None

    def __del__(self):
        """Destructor of MainExperimentCallbacks object
        """

        if self._use_influxdb_log and self._influxdb_collector and self._influxdb_collector.is_open():
            self._influxdb_collector.close()
            del self._influxdb_collector

    @inheritdoc(DehghanCacheCallbacks)
    def on_episode_start(self, worker: RolloutWorker, base_env: BaseEnv, policies: Dict[str, Policy],
                         episode: MultiAgentEpisode, **kwargs):
        super().on_episode_start(worker, base_env, policies, episode)
        self._xi = self._policy.config['callbacks_config']['xi']
        self._perf_measure_interval = self._policy.config['callbacks_config']['perf_measure_interval']
        self._use_influxdb_log = self._policy.config['callbacks_config']['use_influxdb_log']
        if self._use_influxdb_log:
            if not self._influxdb_collector:
                self._influxdb_collector = InfluxDBCollector()
            if self._influxdb_collector and not self._influxdb_collector.is_open():
                influxdb_log_config = self._policy.config['callbacks_config']['influxdb_log_config']
                influxdb_log_config['perf_measure_interval'] = self._perf_measure_interval
                self._influxdb_collector.connect(influxdb_log_config)
            self._influxdb_collect_cnt = 0
        self._prev_env_time = 0.
        self._weights = np.ones(shape=(self._policy.n,), dtype=np.float)
        self._sizes = np.ones(shape=(self._policy.n,), dtype=np.float)
        self._popularities = np.zeros(shape=(self._policy.n,), dtype=np.int)
        self._hits = np.zeros(shape=(self._policy.n,), dtype=np.int)
        self._acc_popularities = np.zeros(shape=(self._policy.n,), dtype=np.int)
        self._acc_hits = np.zeros(shape=(self._policy.n,), dtype=np.int)
        self._episode_step_cnt = 0
        self._algorithm = self._policy.config['callbacks_config']['algorithm']
        self._utility_type = self._policy.config['utility_type']
        self._beta = self._policy.config['utility_config']['beta']
        self._b = self._policy.config['b_0'] if 'b_0' in self._policy.config.keys() else 0
        self._c_type = self._policy.config['c_type']
        self._c_coeff = self._policy.config['c_coeff']
        self._w_preprocess_type = self._policy.config['w_preprocess_type']
        self._epsilon = self._policy.config['callbacks_config']['epsilon']
        self._ws_groups = self._policy.config['callbacks_config']['ws_groups']
        self._optimal_objectives = self._policy.config['callbacks_config']['optimal_objectives']
        self._baseline_objectives = self._policy.config['callbacks_config']['baseline_objectives']
        self._acc_stats_renewal_times = self._policy.config['callbacks_config']['acc_stats_renewal_times']
        self._optimal_obj = self._policy.config['callbacks_config']['optimal_obj']
        self._last_stats_renewal_time = 0.
        self._mean_objs = []
        self._optimal_objectives_ = []
        self._baseline_objectives_ = []
        self._new_workload = True
        if self._beta == np.inf:
            self._beta = 10.

    @inheritdoc(DehghanCacheCallbacks)
    def on_episode_step(self, worker: RolloutWorker, base_env: BaseEnv, episode: MultiAgentEpisode, **kwargs):
        last_obs = episode.last_observation_for()
        last_info = episode.last_info_for()
        env_time = last_obs[0]
        i = int(last_obs[1])
        w = last_obs[2]
        s = last_obs[3]
        hit = True if last_obs[5] == 1. else False
        self._weights[i] = w
        self._sizes[i] = s
        self._popularities[i] += 1
        self._acc_popularities[i] += 1
        self._hits[i] += 1 if hit else 0
        self._acc_hits[i] += 1 if hit else 0

        # 'last_info == None' means that a step is the first one of episode as a result of gym.reset() of OpenAI Gym
        if last_info is None:
            logger.debug('last_info is None. episode {}. It happens when env.reset() is called.'
                         .format(episode.episode_id))
        else:
            logger.debug('last_info={}'.format(last_info))
            if ((int(env_time / self._perf_measure_interval) -
                 int(self._prev_env_time / self._perf_measure_interval)) >= 1.):
                hs = np.array([float(self._hits[i]) / float(self._popularities[i]) if self._popularities[i] > 0 else 0.
                               for i in range(0, self._policy.n)])
                acc_hs = np.array([float(self._acc_hits[i]) / float(self._acc_popularities[i])
                                   if self._acc_popularities[i] > 0 else 0. for i in range(0, self._policy.n)])
                b_star = last_info['cache_size']
                cache_used = last_info['cache_used']
                lambdas = np.array([float(self._popularities[i]) / self._perf_measure_interval
                                    for i in range(0, self._policy.n)])
                acc_lambdas = np.array([float(self._acc_popularities[i]) / (env_time - self._last_stats_renewal_time)
                                        for i in range(0, self._policy.n)])
                if self._ws_groups:
                    ws = acc_ws = np.array(self._ws_groups[0])
                elif self._w_preprocess_type == 'lambda-as-w':
                    ws = lambdas
                    acc_ws = acc_lambdas
                elif self._w_preprocess_type == 'lambda-weighted':
                    ws = np.array([lambdas[i] * self._weights[i] for i in range(0, self._policy.n)])
                    acc_ws = np.array([acc_lambdas[i] * self._weights[i] for i in range(0, self._policy.n)])
                else:
                    ws = acc_ws = self._weights
                obj_value, util_value, cache_cost_value = \
                    self._compute_obj_(ws, self._policy.ss, hs, self._policy.n, b_star, self._b, float(cache_used),
                                       self._xi, self._c_type, self._c_coeff, self._epsilon)
                acc_obj_value, acc_util_value, acc_cache_cost_value = \
                    self._compute_obj_(acc_ws, self._policy.ss, acc_hs, self._policy.n, b_star, self._b,
                                       float(cache_used), self._xi, self._c_type, self._c_coeff, self._epsilon)
                prev_mean_obj_value = self._mean_objs[-1] if self._mean_objs else 0.
                n_objs = float(self._episode_step_cnt)
                mean_obj_value = n_objs * prev_mean_obj_value / (n_objs + 1.) + obj_value / (n_objs + 1.)
                oi_agg_req_rate = np.sum(self._popularities) / self._perf_measure_interval
                norm_oi_obj_value = obj_value / self._optimal_obj
                norm_ep_obj_value = acc_obj_value / self._optimal_obj
                norm_ep_lta_oi_obj_value = mean_obj_value / self._optimal_obj
                if self._use_influxdb_log:
                    info = {'episode_oi_step_cnt': self._episode_step_cnt,
                            'oi_agg_req_rate': oi_agg_req_rate,
                            'oi_obj_value': obj_value,
                            'norm_oi_obj_value': norm_oi_obj_value,
                            'oi_cache_size': b_star,
                            'ep_obj_value': acc_obj_value,
                            'norm_ep_obj_value': norm_ep_obj_value,
                            'ep_lta_oi_obj_value': mean_obj_value,
                            'norm_ep_lta_oi_obj_value': norm_ep_lta_oi_obj_value,
                            'algorithm': self._algorithm}
                    self._influxdb_collector.add_oi_step_point(info)
                    if self._episode_step_cnt % 10 == 0:
                        self._influxdb_collector.write_points()
                        logger.info('episode={}, episode_step_cnt={} is passed.'
                                    .format(episode.episode_id, self._episode_step_cnt))
                    self._influxdb_collect_cnt += 1
                self._mean_objs.append(mean_obj_value)
                if self._optimal_objectives:
                    self._optimal_objectives_.append(self._optimal_objectives[0])
                if self._baseline_objectives:
                    self._baseline_objectives_.append(self._baseline_objectives[0])
                msg = ('Step {} - time: {} / objective: {} / accumulated objective: {}/ cache cost: {} / cache size: {}'
                       ' / cache usage: {}'.
                       format(self._episode_step_cnt, env_time, obj_value, acc_obj_value, cache_cost_value, b_star,
                              cache_used))
                if self._policy.__class__.__name__ == 'DehghanCachePolicy':
                    msg += ' / alpha: {}'.format(self._policy._alpha)
                logger.info(msg)
                self._episode_step_cnt += 1
                self._popularities = np.zeros(shape=(self._policy.n,), dtype=np.int)
                self._hits = np.zeros(shape=(self._policy.n,), dtype=np.int)
        if env_time > self._acc_stats_renewal_times[0]:
            if self._ws_groups:
                self._ws_groups.pop(0)
            if self._optimal_objectives:
                self._optimal_objectives.pop(0)
            if self._baseline_objectives:
                self._baseline_objectives.pop(0)
            self._new_workload = True
            self._last_stats_renewal_time = self._acc_stats_renewal_times.pop(0)
            self._popularities = np.zeros(shape=(self._policy.n,), dtype=np.int)
            self._hits = np.zeros(shape=(self._policy.n,), dtype=np.int)
            self._acc_popularities = np.zeros(shape=(self._policy.n,), dtype=np.int)
            self._acc_hits = np.zeros(shape=(self._policy.n,), dtype=np.int)
        self._prev_env_time = env_time

    @inheritdoc(DehghanCacheCallbacks)
    def on_episode_end(self, worker: RolloutWorker, base_env: BaseEnv, policies: Dict[str, Policy],
                       episode: MultiAgentEpisode, **kwargs):
        logger.debug('on_episode_end of episode {} is called.'.format(episode.episode_id))
        if self._use_influxdb_log:
            self._influxdb_collector.write_points()

    def _compute_obj_(self, ws: np.ndarray, ss: np.ndarray, hs: np.ndarray, n: int, b_star: float, b: float,
                      cache_used: float, xi: float = 0., c_type: str = 'linear', c_coeff: float = 0.01,
                      epsilon: float = 1e-6):
        if self._utility_type == 'lru':
            sum_u = sum([uf.LruUtilityFunction.compute_u_(ws[i], ss[i], hs[i], epsilon) for i in range(0, n)])
        elif self._utility_type == 'fifo':
            sum_u = sum([uf.FifoUtilityFunction.compute_u_(ws[i], ss[i], hs[i], epsilon) for i in range(0, n)])
        else:
            sum_u = sum([uf.BetaFairnessUtilityFunction.compute_u_(ws[i], hs[i], self._beta, epsilon)
                        for i in range(0, n)])
        c = compute_c(c_type, c_coeff, b_star - b)
        return sum_u - xi * c, sum_u, c

    def _compute_avg_hit_prob(self):
        popularity_sum = np.sum(self._popularities)
        weights = [float(p) / float(popularity_sum) if popularity_sum > 0 else 0. for p in self._popularities]
        return np.sum([weights[i] * float(self._hits[i]) / float(self._popularities[i])
                       if self._popularities[i] > 0 else 0. for i in range(0, self._policy.n)])
