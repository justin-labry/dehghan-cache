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


class Experiment6Callbacks(DehghanCacheCallbacks):
    DEFAULT_CONFIG = {
        # Importance weight for cache cost in performance objective compared to utility
        'xi': 5.,

        'perf_measure_interval': 1.,    # Performance measurement interval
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
        'ref_objectives': None,
        'stats_renewal_times': np.inf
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
        self._episode_step_cnt = None
        self._hit_prob = None
        self._algorithm = None
        self._utility_type = None
        self._beta = None
        self._c_type = None
        self._c_coeff = None
        self._w_preprocess_type = None
        self._epsilon = None
        self._result_output_file_name = None
        self._ws_groups = None
        self._ref_objs = None
        self._stats_renewal_times = None
        self._last_stats_renewal_time = None
        self._objs = None
        self._ref_objs_ = None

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
        self._episode_step_cnt = 0
        self._hit_prob = [0.] * self._policy.n
        self._algorithm = self._policy.config['callbacks_config']['algorithm']
        self._utility_type = self._policy.config['utility_type']
        self._beta = self._policy.config['utility_config']['beta']
        self._c_type = self._policy.config['c_type']
        self._c_coeff = self._policy.config['c_coeff']
        self._w_preprocess_type = self._policy.config['w_preprocess_type']
        self._epsilon = self._policy.config['epsilon']
        self._result_output_file_name = self._policy.config['callbacks_config']['result_output_file_name']
        self._ws_groups = self._policy.config['callbacks_config']['ws_groups']
        self._ref_objs = self._policy.config['callbacks_config']['ref_objectives']
        self._stats_renewal_times = self._policy.config['callbacks_config']['stats_renewal_times']
        self._last_stats_renewal_time = 0.
        self._objs = []
        self._ref_objs_ = []
        episode.user_data['obj_value'] = []
        episode.user_data['util_value'] = []
        episode.user_data['cache_cost_value'] = []
        episode.user_data['cache_size'] = []
        episode.user_data['cache_used'] = []
        episode.user_data['avg_hit_prob'] = []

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
        self._hits[i] += 1 if hit else 0

        # 'last_info == None' means that a step is the first one of episode as a result of gym.reset() of OpenAI Gym
        if last_info is None:
            logger.debug('last_info is None. episode {}. It happens when env.reset() is called.'
                         .format(episode.episode_id))
        else:
            logger.debug('last_info={}'.format(last_info))
            if ((int(env_time / self._perf_measure_interval) -
                 int(self._prev_env_time / self._perf_measure_interval)) >= 1.):
                if env_time > self._stats_renewal_times[0]:
                    if self._ws_groups:
                        self._ws_groups.pop(0)
                    if self._ref_objs:
                        self._ref_objs.pop(0)
                    self._last_stats_renewal_time = self._stats_renewal_times.pop(0)
                    self._popularities = np.zeros(shape=(self._policy.n,), dtype=np.int)
                    self._hits = np.zeros(shape=(self._policy.n,), dtype=np.int)
                hs = np.array([float(self._hits[i]) / float(self._popularities[i]) if self._popularities[i] > 0 else 0.
                               for i in range(0, self._policy.n)])
                b = last_info['cache_size']
                cache_used = last_info['cache_used']
                lambdas = np.array([float(self._popularities[i]) / (env_time - self._last_stats_renewal_time)
                                    for i in range(0, self._policy.n)])
                if self._ws_groups:
                    ws = np.array(self._ws_groups[0])
                elif self._w_preprocess_type == 'lambda-as-w':
                    ws = lambdas
                elif self._w_preprocess_type == 'lambda-weighted':
                    ws = np.array([lambdas[i] * self._weights[i] for i in range(0, self._policy.n)])
                else:
                    ws = self._weights
                obj_value, util_value, cache_cost_value = self._compute_obj_(ws, self._policy.ss, hs, self._policy.n, b,
                                                                             self._xi, self._c_type, self._c_coeff,
                                                                             self._epsilon)
                avg_hit_prob = self._compute_avg_hit_prob()
                episode.user_data['obj_value'].append(obj_value)
                episode.user_data['util_value'].append(util_value)
                episode.user_data['cache_cost_value'].append(cache_cost_value)
                episode.user_data['cache_size'].append(b)
                episode.user_data['cache_used'].append(cache_used)
                episode.user_data['avg_hit_prob'].append(avg_hit_prob)
                if self._use_influxdb_log:
                    info = {'episode_id': episode.episode_id,
                            'episode_step_cnt': self._episode_step_cnt,
                            'obj_value': obj_value,
                            'util_value': util_value,
                            'cache_cost_value': cache_cost_value,
                            'cache_size': b,
                            'cache_used': cache_used,
                            'avg_hit_prob': avg_hit_prob}
                    self._hit_prob = [0] * self._policy.n
                    for i in range(0, self._policy.n):
                        self._hit_prob[i] = hs[i]
                    additional_info = {'hit_prob_estimation': self._hit_prob, 'algorithm': self._algorithm}
                    self._influxdb_collector.add_step_point(info, additional_info)
                    if self._episode_step_cnt % 10 == 0:
                        self._influxdb_collector.write_points()
                        logger.info('episode={}, episode_step_cnt={} is passed.'
                                    .format(episode.episode_id, self._episode_step_cnt))
                    self._influxdb_collect_cnt += 1
                self._objs.append(obj_value)
                if self._ref_objs:
                    self._ref_objs_.append(self._ref_objs[0])
                msg = ('Step {} - time: {} / objective: {} / cache usage: {}'.
                       format(self._episode_step_cnt, env_time, obj_value, cache_used))
                if self._policy.__class__.__name__ == 'DehghanCachePolicy':
                    msg += ' / alpha: {}'.format(self._policy._alpha)
                logger.info(msg)
                self._episode_step_cnt += 1
        self._prev_env_time = env_time

    @inheritdoc(DehghanCacheCallbacks)
    def on_episode_end(self, worker: RolloutWorker, base_env: BaseEnv, policies: Dict[str, Policy],
                       episode: MultiAgentEpisode, **kwargs):
        logger.debug('on_episode_end of episode {} is called.'.format(episode.episode_id))
        obj_value_mean = np.mean(episode.user_data['obj_value'])
        util_value_mean = np.mean(episode.user_data['util_value'])
        cache_cost_value_mean = np.mean(episode.user_data['cache_cost_value'])
        cache_size_mean = np.mean(episode.user_data['cache_size'])
        cache_used_mean = np.mean(episode.user_data['cache_used'])
        avg_hit_prob_mean = np.mean(episode.user_data['avg_hit_prob'])
        logger.info('episode {} ended with length {}, obj_value_mean {}, util_value_mean {}, cache_cost_value_mean {},'
                    'cache_size_mean {}, avg_hit_prob_mean {}'
                    .format(episode.episode_id, episode.length, obj_value_mean, util_value_mean, cache_cost_value_mean,
                            cache_size_mean, avg_hit_prob_mean))
        episode.custom_metrics['episode_obj_value'] = obj_value_mean
        episode.custom_metrics['episode_util_value'] = util_value_mean
        episode.custom_metrics['episode_cache_cost_value'] = cache_cost_value_mean
        episode.custom_metrics['episode_cache_size'] = cache_size_mean
        episode.custom_metrics['episode_cache_used'] = cache_used_mean
        episode.custom_metrics['episode_avg_hit_prob'] = avg_hit_prob_mean
        if self._use_influxdb_log:
            self._influxdb_collector.write_points()
        objs = np.array(self._objs)
        ref_objs = np.array(self._ref_objs_)
        np.savez(self._result_output_file_name, objs=objs)
        np.savez(self._result_output_file_name + '_numerical', objs=ref_objs)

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

    def _compute_avg_hit_prob(self):
        popularity_sum = np.sum(self._popularities)
        weights = [float(p) / float(popularity_sum) if popularity_sum > 0 else 0. for p in self._popularities]
        return np.sum([weights[i] * float(self._hits[i]) / float(self._popularities[i])
                       if self._popularities[i] > 0 else 0. for i in range(0, self._policy.n)])
