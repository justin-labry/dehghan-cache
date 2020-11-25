# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

import logging
import numpy as np

from dehghan_cache.from_contribs.util import inheritdoc
from dehghan_cache.evaluation.dehghan_cache_callbacks import DehghanCacheCallbacks
from experiments.evaluation.influxdb_collector import InfluxDBCollector
from ray.rllib.env import BaseEnv
from ray.rllib.evaluation import MultiAgentEpisode, RolloutWorker
from ray.rllib.policy import Policy
from typing import Dict


logger = logging.getLogger(__name__)


class Experiment0Callbacks(DehghanCacheCallbacks):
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
        }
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
        self._popularities = None
        self._hits = None
        self._episode_step_cnt = None
        self._hit_prob = None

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
        self._popularities = np.zeros(shape=(self._policy.n, ), dtype=np.int)
        self._hits = np.zeros(shape=(self._policy.n, ), dtype=np.int)
        self._episode_step_cnt = 0
        self._hit_prob = [0.] * self._policy.n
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
        hit = True if last_obs[3] == 1. else False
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
                hs = last_info['hit_prob_estimation']
                hs_ = np.array([hs[i] if hs.get(i, None) else 0. for i in range(0, self._policy.n)])
                b = last_info['cache_size']
                cache_used = last_info['cache_used']
                obj_value, util_value, cache_cost_value = self._compute_obj(hs_, self._policy.n, b)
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
                    for i, h in hs.items():
                        self._hit_prob[i] = h
                    additional_info = {'hit_prob_estimation': self._hit_prob}
                    self._influxdb_collector.add_step_point(info, additional_info)
                    if self._episode_step_cnt % 10 == 0:
                        self._influxdb_collector.write_points()
                        logger.info('episode={}, episode_step_cnt={} is passed.'
                                    .format(episode.episode_id, self._episode_step_cnt))
                    self._influxdb_collect_cnt += 1
                self._popularities = np.zeros(shape=(self._policy.n, ), dtype=np.int)
                self._hits = np.zeros(shape=(self._policy.n, ), dtype=np.int)
                self._episode_step_cnt += 1
                self._prev_env_time = env_time
        # self._prev_env_time = env_time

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

    def _compute_avg_hit_prob(self):
        popularity_sum = np.sum(self._popularities)
        weights = [float(p) / float(popularity_sum) for p in self._popularities]
        return np.sum([weights[i] * float(self._hits[i]) / float(self._popularities[i])
                       if self._popularities[i] > 0 else 0. for i in range(0, self._policy.n)])
