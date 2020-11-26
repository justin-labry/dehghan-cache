# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

import dehghan_cache.utility_functions as uf

from dehghan_cache.cost_function import compute_c
from experiments.experiment0.experiment0_callbacks import *


logger = logging.getLogger(__name__)


class Experiment3Callbacks(Experiment0Callbacks):
    DEFAULT_CONFIG = Experiment0Callbacks.DEFAULT_CONFIG.update({'algorithm': 'dehghan'})

    @inheritdoc(Experiment0Callbacks)
    def __init__(self, legacy_callbacks_dict: Dict[str, callable] = None):
        super().__init__(legacy_callbacks_dict)
        self._algorithm = None
        self._utility_type = None
        self._beta = None
        self._c_type = None
        self._c_coeff = None
        self._epsilon = None

    @inheritdoc(Experiment0Callbacks)
    def on_episode_start(self, worker: RolloutWorker, base_env: BaseEnv, policies: Dict[str, Policy],
                         episode: MultiAgentEpisode, **kwargs):
        super().on_episode_start(worker, base_env, policies, episode)
        self._algorithm = self._policy.config['callbacks_config']['algorithm']
        self._utility_type = self._policy.config['utility_type']
        self._beta = self._policy.config['utility_config']['beta']
        self._c_type = self._policy.config['c_type']
        self._c_coeff = self._policy.config['c_coeff']
        self._epsilon = self._policy.config['epsilon']

    @inheritdoc(Experiment0Callbacks)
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
                hs = np.array([float(self._hits[i]) / float(self._popularities[i]) if self._popularities[i] > 0 else 0.
                               for i in range(0, self._policy.n)])
                popularity_sum = np.sum(self._popularities)
                ws = np.array([float(p) / float(popularity_sum) for p in self._popularities])
                b = last_info['cache_size']
                cache_used = last_info['cache_used']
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
                self._popularities = np.zeros(shape=(self._policy.n, ), dtype=np.int)
                self._hits = np.zeros(shape=(self._policy.n, ), dtype=np.int)
                self._episode_step_cnt += 1
                self._prev_env_time = env_time
        # self._prev_env_time = env_time

    def _compute_obj_(self, ws: np.ndarray, ss: np.ndarray, hs: np.ndarray, n: int, b: float, xi: float = 0.,
                      c_type: str = 'linear', c_coeff: float = 0.01, epsilon: float = 10e-6):
        ws_ = ws / np.sum(ws)
        if self._utility_type == 'lru':
            sum_u = sum([uf.LruUtilityFunction.compute_u_(ws_[i], ss[i], hs[i], epsilon) for i in range(0, n)])
        elif self._utility_type == 'fifo':
            sum_u = sum([uf.FifoUtilityFunction.compute_u_(ws_[i], ss[i], hs[i], epsilon) for i in range(0, n)])
        else:
            sum_u = sum([uf.BetaFairnessUtilityFunction.compute_u_(ws_[i], hs[i], self._beta, epsilon)
                         for i in range(0, n)])
        c = compute_c(c_type, c_coeff, b)
        return sum_u - xi * c, sum_u, c
