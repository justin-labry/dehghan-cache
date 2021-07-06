# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

import dehghan_cache.utility_functions as uf
import logging
import numpy as np

from matplotlib import pyplot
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
        'moving_avg_obj_rate': 0.001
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
        self._total_popularities = None
        self._total_hits = None
        self._moving_avg_utilities = None
        self._episode_step_cnt = None
        self._hit_prob = None
        self._algorithm = None
        self._utility_type = None
        self._beta = None
        self._b = None
        self._c_type = None
        self._c_coeff = None
        self._w_preprocess_type = None
        self._epsilon = None
        self._result_output_file_name = None
        self._ws_groups = None
        self._ref_objs = None
        self._acc_stats_renewal_times = None
        self._last_stats_renewal_time = None
        self._objs = None
        self._us = None
        self._cs = None
        self._acc_objs = None
        self._acc_us = None
        self._acc_cs = None
        self._total_objs = None
        self._total_us = None
        self._total_cs = None
        self._moving_avg_objs = None
        self._moving_avg_us = None
        self._moving_avg_cs = None
        self._mean_objs = None
        self._mean_us = None
        self._mean_cs = None
        self._optimal_objectives = None
        self._baseline_objectives = None
        self._moving_avg_obj_rate = None
        self._optimal_objectives_ = None
        self._baseline_objectives_ = None
        self._new_workload = None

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
        self._total_popularities = np.zeros(shape=(self._policy.n,), dtype=np.int)
        self._total_hits = np.zeros(shape=(self._policy.n,), dtype=np.int)
        self._moving_avg_utilities = np.zeros(shape=(self._policy.n,), dtype=np.float)
        self._episode_step_cnt = 0
        self._hit_prob = [0.] * self._policy.n
        self._algorithm = self._policy.config['callbacks_config']['algorithm']
        self._utility_type = self._policy.config['utility_type']
        self._beta = self._policy.config['utility_config']['beta']
        self._b = self._policy.config['b_0'] if 'b_0' in self._policy.config.keys() else 0
        self._c_type = self._policy.config['c_type']
        self._c_coeff = self._policy.config['c_coeff']
        self._w_preprocess_type = self._policy.config['w_preprocess_type']
        self._epsilon = self._policy.config['callbacks_config']['epsilon']
        self._result_output_file_name = self._policy.config['callbacks_config']['result_output_file_name']
        self._ws_groups = self._policy.config['callbacks_config']['ws_groups']
        self._optimal_objectives = self._policy.config['callbacks_config']['optimal_objectives']
        self._baseline_objectives = self._policy.config['callbacks_config']['baseline_objectives']
        self._acc_stats_renewal_times = self._policy.config['callbacks_config']['acc_stats_renewal_times']
        self._moving_avg_obj_rate = self._policy.config['callbacks_config']['moving_avg_obj_rate']
        self._last_stats_renewal_time = 0.
        self._objs = []
        self._us = []
        self._cs = []
        self._acc_objs = []
        self._acc_us = []
        self._acc_cs = []
        self._total_objs = []
        self._total_us = []
        self._total_cs = []
        self._moving_avg_objs = []
        self._moving_avg_us = []
        self._moving_avg_cs = []
        self._mean_objs = []
        self._mean_us = []
        self._mean_cs = []
        self._optimal_objectives_ = []
        self._baseline_objectives_ = []
        self._new_workload = True
        episode.user_data['obj_value'] = []
        episode.user_data['util_value'] = []
        episode.user_data['cache_cost_value'] = []
        episode.user_data['cache_size'] = []
        episode.user_data['cache_used'] = []
        episode.user_data['avg_hit_prob'] = []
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
        self._total_popularities[i] += 1
        self._hits[i] += 1 if hit else 0
        self._acc_hits[i] += 1 if hit else 0
        self._total_hits[i] += 1 if hit else 0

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
                total_hs = np.array([float(self._total_hits[i]) / float(self._total_popularities[i])
                                     if self._total_popularities[i] > 0 else 0. for i in range(0, self._policy.n)])
                b_star = last_info['cache_size']
                cache_used = last_info['cache_used']
                lambdas = np.array([float(self._popularities[i]) / self._perf_measure_interval
                                    for i in range(0, self._policy.n)])
                acc_lambdas = np.array([float(self._acc_popularities[i]) / (env_time - self._last_stats_renewal_time)
                                        for i in range(0, self._policy.n)])
                total_lambdas = np.array([float(self._total_popularities[i]) / env_time
                                          for i in range(0, self._policy.n)])
                if self._ws_groups:
                    ws = acc_ws = total_ws = np.array(self._ws_groups[0])
                elif self._w_preprocess_type == 'lambda-as-w':
                    ws = lambdas
                    acc_ws = acc_lambdas
                    total_ws = total_lambdas
                elif self._w_preprocess_type == 'lambda-weighted':
                    ws = np.array([lambdas[i] * self._weights[i] for i in range(0, self._policy.n)])
                    acc_ws = np.array([acc_lambdas[i] * self._weights[i] for i in range(0, self._policy.n)])
                    total_ws = np.array([total_lambdas[i] * self._weights[i] for i in range(0, self._policy.n)])
                else:
                    ws = acc_ws = total_ws = self._weights
                obj_value, util_value, cache_cost_value = \
                    self._compute_obj_(ws, self._policy.ss, hs, self._policy.n, b_star, self._b, float(cache_used),
                                       self._xi, self._c_type, self._c_coeff, self._epsilon)
                acc_obj_value, acc_util_value, acc_cache_cost_value = \
                    self._compute_obj_(acc_ws, self._policy.ss, acc_hs, self._policy.n, b_star, self._b,
                                       float(cache_used), self._xi, self._c_type, self._c_coeff, self._epsilon)
                moving_avg_obj_value, moving_avg_util_value, moving_avg_cache_cost_value = \
                    self._compute_moving_avg_obj(ws, self._policy.ss, hs, self._policy.n, b_star, self._b,
                                                 float(cache_used), self._xi, self._c_type, self._c_coeff,
                                                 self._epsilon)
                total_obj_value, total_util_value, total_cache_cost_value = \
                    self._compute_obj_(total_ws, self._policy.ss, total_hs, self._policy.n, b_star, self._b,
                                       float(cache_used), self._xi, self._c_type, self._c_coeff, self._epsilon)
                prev_mean_obj_value = self._mean_objs[-1] if self._mean_objs else 0.
                prev_mean_util_value = self._mean_us[-1] if self._mean_us else 0.
                prev_mean_cache_cost_value = self._mean_cs[-1] if self._mean_cs else 0.
                n_objs = float(self._episode_step_cnt)
                mean_obj_value = n_objs * prev_mean_obj_value / (n_objs + 1.) + obj_value / (n_objs + 1.)
                mean_util_value = n_objs * prev_mean_util_value / (n_objs + 1.) + util_value / (n_objs + 1.)
                mean_cache_cost_value = (n_objs * prev_mean_cache_cost_value / (n_objs + 1.) +
                                         cache_cost_value / (n_objs + 1.))
                avg_hit_prob = self._compute_avg_hit_prob()
                episode.user_data['obj_value'].append(obj_value)
                episode.user_data['util_value'].append(util_value)
                episode.user_data['cache_cost_value'].append(cache_cost_value)
                episode.user_data['cache_size'].append(b_star)
                episode.user_data['cache_used'].append(cache_used)
                episode.user_data['avg_hit_prob'].append(avg_hit_prob)
                if self._use_influxdb_log:
                    info = {'episode_id': episode.episode_id,
                            'episode_step_cnt': self._episode_step_cnt,
                            'obj_value': obj_value,
                            'util_value': util_value,
                            'cache_cost_value': cache_cost_value,
                            'cache_size': b_star,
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
                self._us.append(util_value)
                self._cs.append(cache_cost_value)
                self._acc_objs.append(acc_obj_value)
                self._acc_us.append(acc_util_value)
                self._acc_cs.append(acc_cache_cost_value)
                self._total_objs.append(total_obj_value)
                self._total_us.append(total_util_value)
                self._total_cs.append(total_cache_cost_value)
                self._moving_avg_objs.append(moving_avg_obj_value)
                self._moving_avg_us.append(moving_avg_util_value)
                self._moving_avg_cs.append(moving_avg_cache_cost_value)
                self._mean_objs.append(mean_obj_value)
                self._mean_us.append(mean_util_value)
                self._mean_cs.append(mean_cache_cost_value)
                if self._optimal_objectives:
                    self._optimal_objectives_.append(self._optimal_objectives[0])
                if self._baseline_objectives:
                    self._baseline_objectives_.append(self._baseline_objectives[0])
                msg = ('Step {} - time: {} / objective: {} / accumulated objective: {} / moving average objective: {} '
                       '/ cache cost: {} / cache size: {} / cache usage: {}'.
                       format(self._episode_step_cnt, env_time, obj_value, acc_obj_value, moving_avg_obj_value,
                              cache_cost_value, b_star, cache_used))
                if self._policy.__class__.__name__ == 'DehghanCachePolicy':
                    msg += ' / alpha: {}'.format(self._policy._alpha)
                logger.info(msg)
                self._episode_step_cnt += 1
                self._plot_for_test(env_time, hs, acc_hs, lambdas, acc_lambdas, ws, acc_ws)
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
        obj_value_mean = np.mean(episode.user_data['obj_value'])
        util_value_mean = np.mean(episode.user_data['util_value'])
        cache_cost_value_mean = np.mean(episode.user_data['cache_cost_value'])
        cache_size_mean = np.mean(episode.user_data['cache_size'])
        cache_used_mean = np.mean(episode.user_data['cache_used'])
        avg_hit_prob_mean = np.mean(episode.user_data['avg_hit_prob'])
        logger.info('episode {} ended with length {}, obj_value_mean {}, util_value_mean {}, cache_cost_value_mean {},'
                    'cache_size_mean {}, cache_used_mean: {}, avg_hit_prob_mean {}'
                    .format(episode.episode_id, episode.length, obj_value_mean, util_value_mean, cache_cost_value_mean,
                            cache_size_mean, cache_used_mean, avg_hit_prob_mean))
        episode.custom_metrics['episode_obj_value'] = obj_value_mean
        episode.custom_metrics['episode_util_value'] = util_value_mean
        episode.custom_metrics['episode_cache_cost_value'] = cache_cost_value_mean
        episode.custom_metrics['episode_cache_size'] = cache_size_mean
        episode.custom_metrics['episode_cache_used'] = cache_used_mean
        episode.custom_metrics['episode_avg_hit_prob'] = avg_hit_prob_mean
        if self._use_influxdb_log:
            self._influxdb_collector.write_points()
        objs = np.array(self._objs)
        us = np.array(self._us)
        cs = np.array(self._cs)
        acc_objs = np.array(self._acc_objs)
        acc_us = np.array(self._acc_us)
        acc_cs = np.array(self._acc_cs)
        total_objs = np.array(self._total_objs)
        total_us = np.array(self._total_us)
        total_cs = np.array(self._total_cs)
        mean_objs = np.array(self._mean_objs)
        mean_us = np.array(self._mean_us)
        mean_cs = np.array(self._mean_cs)
        moving_objs = np.array(self._moving_avg_objs)
        moving_us = np.array(self._moving_avg_us)
        moving_cs = np.array(self._moving_avg_cs)
        optimal_objectives = np.array(self._optimal_objectives_)
        baseline_objectives = np.array(self._baseline_objectives_)
        np.savez(self._result_output_file_name + '_objs', objs=objs)
        np.savez(self._result_output_file_name + '_utilities', objs=us)
        np.savez(self._result_output_file_name + '_cache_costs', objs=cs)
        np.savez(self._result_output_file_name + '_acc_objs', objs=acc_objs)
        np.savez(self._result_output_file_name + '_acc_utilities', objs=acc_us)
        np.savez(self._result_output_file_name + '_acc_cache_costs', objs=acc_cs)
        np.savez(self._result_output_file_name + '_total_objs', objs=total_objs)
        np.savez(self._result_output_file_name + '_total_utilities', objs=total_us)
        np.savez(self._result_output_file_name + '_total_cache_costs', objs=total_cs)
        np.savez(self._result_output_file_name + '_mean_objs', objs=mean_objs)
        np.savez(self._result_output_file_name + '_mean_utilities', objs=mean_us)
        np.savez(self._result_output_file_name + '_mean_cache_costs', objs=mean_cs)
        np.savez(self._result_output_file_name + '_moving_objs', objs=moving_objs)
        np.savez(self._result_output_file_name + '_moving_utilities', objs=moving_us)
        np.savez(self._result_output_file_name + '_moving_cache_costs', objs=moving_cs)
        np.savez(self._result_output_file_name + '_optimal_objs', objs=optimal_objectives)
        np.savez(self._result_output_file_name + '_baseline_objs', objs=baseline_objectives)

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

    def _compute_moving_avg_obj(self, ws: np.ndarray, ss: np.ndarray, hs: np.ndarray, n: int, b_star: float, b: float,
                                cache_used: float, xi: float = 0., c_type: str = 'linear', c_coeff: float = 0.01,
                                epsilon: float = 1e-6):
        if self._utility_type == 'lru':
            compute_u = (lambda i: uf.LruUtilityFunction.compute_u_(ws[i], ss[i], hs[i], epsilon))
        elif self._utility_type == 'fifo':
            compute_u = (lambda i: uf.FifoUtilityFunction.compute_u_(ws[i], ss[i], hs[i], epsilon))
        else:
            compute_u = (lambda i: uf.BetaFairnessUtilityFunction.compute_u_(ws[i], hs[i], self._beta, epsilon))
        if self._new_workload:
            moving_avg_obj_rate = 1.
            self._new_workload = False
        else:
            moving_avg_obj_rate = self._moving_avg_obj_rate
        for i_ in range(1, n):
            self._moving_avg_utilities[i_] = ((1 - moving_avg_obj_rate) * self._moving_avg_utilities[i_] +
                                              moving_avg_obj_rate * compute_u(i_))
        sum_u = np.sum(self._moving_avg_utilities)
        c = compute_c(c_type, c_coeff, b_star - b)
        return sum_u - xi * c, sum_u, c

    def _plot_for_test(self, env_time, hs, acc_hs, lambdas, acc_lambdas, ws, acc_ws):
        if np.inf < env_time:
            xs = range(0, self._policy.n)
            pyplot.figure(0)
            pyplot.plot(xs, hs, label='Hit probabilities (Avg.: {})'.format(np.mean(hs)))
            pyplot.plot(xs, acc_hs, label='Acc. hit probabilities (Avg.: {})'.format(np.mean(acc_hs)))
            pyplot.legend(loc='lower left', bbox_to_anchor=(0, 1.02))
            pyplot.tight_layout()
            pyplot.savefig('hs')
            pyplot.figure(1)
            pyplot.plot(xs, lambdas, label='Arrival rate (Avg.: {})'.format(np.mean(lambdas)))
            pyplot.plot(xs, acc_lambdas, label='Acc. arrival rate (Avg.: {})'.format(np.mean(acc_lambdas)))
            pyplot.legend(loc='lower left', bbox_to_anchor=(0, 1.02))
            pyplot.tight_layout()
            pyplot.savefig('lambdas')
            pyplot.figure(2)
            us = [uf.BetaFairnessUtilityFunction.compute_u_(ws[i], hs[i], self._beta, self._epsilon)
                  for i in range(0, self._policy.n)]
            acc_us = [uf.BetaFairnessUtilityFunction.compute_u_(acc_ws[i], acc_hs[i], self._beta, self._epsilon)
                      for i in range(0, self._policy.n)]
            pyplot.plot(xs, us, label='Utilities (Avg.: {})'.format(np.mean(us)))
            pyplot.plot(xs, acc_us, label='Acc. utilities (Avg.: {})'.format(np.mean(acc_us)))
            pyplot.plot(xs, self._moving_avg_utilities,
                        label='Moving avg. utilities (Avg.: {})'.format(np.mean(self._moving_avg_utilities)))
            pyplot.legend(loc='lower left', bbox_to_anchor=(0, 1.02))
            pyplot.tight_layout()
            pyplot.savefig('us')
