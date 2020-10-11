# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

import logging
import numpy as np

from dehghan_cache.cost_function import compute_c
from dehghan_cache.evaluation.influxdb_collector import InfluxDBCollector
from ray.rllib.agents.callbacks import DefaultCallbacks
from ray.rllib.env import BaseEnv
from ray.rllib.evaluation import MultiAgentEpisode, RolloutWorker
from ray.rllib.policy import Policy
from typing import Dict


logger = logging.getLogger(__name__)


class DehghanCacheCallbacks(DefaultCallbacks):
    def __init__(self, legacy_callbacks_dict: Dict[str, callable] = None):
        super().__init__(legacy_callbacks_dict)
        self._policy = None
        self._c_type = None
        self._c_coeff = None
        self._xi = None
        self._perf_measure_interval = None
        self._prev_env_time = None
        self._use_influxdb_log = False
        self._influxdb_collector = None
        self._influxdb_collect_cnt = 0

    def __del__(self):
        if self._use_influxdb_log and self._influxdb_collector and self._influxdb_collector.is_open():
            self._influxdb_collector.close()
            del self._influxdb_collector

    def on_episode_start(self, worker: RolloutWorker, base_env: BaseEnv, policies: Dict[str, Policy],
                         episode: MultiAgentEpisode, **kwargs):
        logger.debug('on_episode_start of episode {} is called.'.format(episode.episode_id))
        self._policy = policies['default_policy']
        self._c_type = self._policy.config['c_type']
        self._c_coeff = self._policy.config['c_coeff']
        self._xi = self._policy.config['callbacks_config']['xi']
        self._perf_measure_interval = self._policy.config['callbacks_config']['perf_measure_interval']
        self._prev_env_time = 0.
        self._use_influxdb_log = self._policy.config['callbacks_config']['use_influxdb_log']
        if self._use_influxdb_log:
            if not self._influxdb_collector:
                self._influxdb_collector = InfluxDBCollector()
            if self._influxdb_collector and not self._influxdb_collector.is_open():
                influxdb_log_config = self._policy['influxdb_log_config']
                self._influxdb_collector.connect(influxdb_log_config)
            self._influxdb_collect_cnt = 0
        episode.user_data['obj_value'] = []
        episode.user_data['util_value'] = []
        episode.user_data['cache_cost_value'] = []
        episode.user_data['cache_size'] = []

    def on_episode_step(self, worker: RolloutWorker, base_env: BaseEnv, episode: MultiAgentEpisode, **kwargs):
        logger.debug('on_episode_step of episode {} is called.'.format(episode.episode_id))
        last_info = episode.last_info_for()
        if last_info is None:
            logger.debug('last_info is None. episode {}. It happens when env.reset() is called.'
                         .format(episode.episode_id))
        else:
            logger.debug('last_info={}'.format(last_info))
            env_time = last_info['env_time']
            if ((int(env_time / self._perf_measure_interval) -
                 int(self._prev_env_time / self._perf_measure_interval)) >= 1.):
                hs = last_info['hit_prob_estimation']
                b = last_info['cache_size']
                cache_used = last_info['cache_used']
                obj_value, util_value, cache_cost_value = self._compute_obj(hs, b)
                episode.user_data['obj_value'].append(obj_value)
                episode.user_data['util_value'].append(util_value)
                episode.user_data['cache_cost_value'].append(cache_cost_value)
                episode.user_data['cache_size'].append(b)
                if self._use_influxdb_log:
                    info = {'episode_id': self._episode_id,
                            'episode_step_cnt': self._episode_step_cnt,
                            'obj_value': obj_value,
                            'util_value': util_value,
                            'cache_cost_value': cache_cost_value,
                            'cache_size': b,
                            'cache_used': cache_used}
                    additional_info = {'hit_prob_estimation': hs}
                    self._influxdb_collector.add_step_point(info, additional_info)
                    if self._episode_step_cnt % 10 == 0:
                        self._influxdb_collector.write_points()
                        logger.info('episode={}, episode_step_cnt={} is passed.'
                                    .format(self._episode_id, self._episode_step_cnt))
                    self._influxdb_collect_cnt += 1
            self._prev_env_time = env_time

    def on_episode_end(self, worker: RolloutWorker, base_env: BaseEnv, policies: Dict[str, Policy],
                       episode: MultiAgentEpisode, **kwargs):
        logger.debug('on_episode_end of episode {} is called.'.format(episode.episode_id))
        obj_value_mean = np.mean(episode.user_data['obj_value'])
        util_value_mean = np.mean(episode.user_data['util_value'])
        cache_cost_value_mean = np.mean(episode.user_data['cache_cost_value'])
        cache_size_mean = np.mean(episode.user_data['cache_size'])
        logger.info('episode {} ended with length {}, obj_value_mean {}, util_value_mean {}, cache_cost_value_mean {},'
                    'cache_size_mean {}'
                    .format(episode.episode_id, episode.length, obj_value_mean, util_value_mean, cache_cost_value_mean,
                            cache_size_mean))
        episode.custom_metrics['episode_obj_value'] = obj_value_mean
        episode.custom_metrics['episode_util_value'] = util_value_mean
        episode.custom_metrics['episode_cache_cost_value'] = cache_cost_value_mean
        episode.custom_metrics['episode_cache_size'] = cache_size_mean
        if self._use_influxdb_log:
            self._influxdb_collector.write_points()

    def _compute_obj(self, hs: dict, b: float):
        """Computes an objective value defined in our research

        :param hs: Dictionary of (i, h) where i is content ID and h is its corresponding hit probability
        :param b: Cache size
        :return: Objective value defined in our research
        """

        xi = self._xi
        sum_u = sum([self._policy.utility_function.compute_u(i, h) for i, h in hs.items()])
        c = compute_c(self._c_type, self._c_coeff, b)
        return sum_u - xi * c, sum_u, c
