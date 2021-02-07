"""Dummy network caching policy that may be useful for performance monitoring-only purpose. For example, we may use this
dummy policy as a passive one that measures the performance of self-act caching environment such as LFU, LRU or FIFO
algorithm case. Of course, the self-act environment will ignore the random actions from dummy policy
"""

# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>


import gym
import logging
import numpy as np

from dehghan_cache.from_contribs.random_policy import RandomPolicy
from ray.rllib.policy.sample_batch import SampleBatch
from ray.rllib.utils.annotations import DeveloperAPI, override


logger = logging.getLogger(__name__)


class DummyCachePolicy(RandomPolicy):
    """class that implements dummy caching policy on RLlib
    """

    @DeveloperAPI
    def __init__(self, observation_space: gym.Space, action_space: gym.Space, config: dict):
        """Constructor of Dehghan's TTL Cache policy object

        :param observation_space: Observation space of environments
        :param action_space: Action space of environments
        :param config: Dictionary that includes configuration parameters
        """

        # Type of utility function: 'beta-fairness', 'fifo', and 'lru'. Default is 'beta-fairness'
        self._utility_type = config['utility_type']

        # Input value of utility function: 'hit-probability' and 'hit-rate'. Default is 'hit-probability'
        self._utility_input = config['utility_config']['input']

        # Fairness parameter of utility function (See the beginning of Section V in the ref. 1)
        self._beta = config['utility_config']['beta']

        self._epsilon = config['epsilon']  # Small instead-of-zero value for avoiding divide-by-zero error
        import dehghan_cache.utility_functions
        if self._utility_type == 'fifo':
            self._u = dehghan_cache.utility_functions.FifoUtilityFunction(self, self._epsilon)
        elif self._utility_type == 'lru':
            self._u = dehghan_cache.utility_functions.LruUtilityFunction(self, self._epsilon)
        else:
            self._u = dehghan_cache.utility_functions.BetaFairnessUtilityFunction(self, self._epsilon, self._beta)

        # A trick: In the IcarusGym environment, index begins from 1 instead of 0. Thus, we should use index n for n
        # contents
        self._n = config['n'] + 1   # Number of contents

        self._ws = np.ones(shape=(self._n,), dtype=np.float) * config['w_0']    # Content weight vector
        self._ss = np.ones(shape=(self._n,), dtype=np.float) * config['s_0']    # Content size vector

        # Type of cost for extra storage: 'linear', 'cubic', 'square', and 'exponential' ('exp'). Default is 'linear'
        self._c_type = config['c_type']

        self._c_coeff = config['c_coeff']   # Coefficient of cost function for extra storage

        # Type of weight preprocessing: 'none', 'lambda-as-w', and 'lambda-weighted'. 'none' means that weight is used
        # as it is received from environment. 'lambda-as-w' means that arrival rate is used as weight instead of the one
        # received from environment. 'lambda-weighted' means that weight is re-weighted by arrival rate. In short,
        # w = lambda * w. Default is 'none'
        self._w_preprocess_type = config['w_preprocess_type']

        self._epsilon = config['epsilon']   # Small instead-of-zero value for avoiding divide-by-zero error

        # Estimation type of arrival rate: 'moving-average' and 'total-average'
        self._arrival_rate_estimate_type = config['arrival_rate_estimate_type']

        # Update rate for arrival rate estimate. Effective for 'moving-average' estimate type
        self._lr_arrival_rate = config['arrival_rate_estimate_config']['lr']

        # Duration of experience the agent have after initialization. The term 'experience' includes multiple episodes
        self._total_experience_duration = 0.

        self._arrival_nums = np.zeros(shape=(self._n,), dtype=np.int)   # Arrival number vector
        self._lambdas = np.array([0.] * self._n)                        # Arrival rate vector
        self._prev_env_time = 0.                                        # Previous decision making time in environment
        if self._w_preprocess_type == 'lambda-as-w' or self._w_preprocess_type == 'lambda-weighted':
            # Set _ws[i] as zero if we use arrival rate as weight or re-weight ws by arrival rate
            self._ws = self._ws * 0.

        super().__init__(observation_space, action_space, config)

    @override(RandomPolicy)
    def learn_on_batch(self, sample_batch: list):
        """Conducts gradient method to update TTL that corresponds to observation in sample batch

        :param sample_batch: List of SampleBatch objects
        :return: Dictionary of extra metadata about learning
        """

        observations = sample_batch[SampleBatch.CUR_OBS]
        for obs in observations:
            env_time = obs[0]
            i = int(obs[1])
            w = obs[2]
            self._update_arrival_rate(env_time, i)
            lambda_ = self._lambdas[i]
            if self._w_preprocess_type == 'lambda-as-w':
                self._ws[i] = lambda_
            elif self._w_preprocess_type == 'lambda-weighted':
                self._ws[i] = lambda_ * w
            else:
                self._ws[i] = w
        return {}

    def w(self, i):
        """Returns weight of content i

        :param i: Content ID
        :return: Weight of content i
        """

        return self._ws[i]

    def s(self, i):
        """Returns weight of content i

        :param i: Content ID
        :return: Weight of content i
        """

        return self._ss[i]

    def _update_arrival_rate(self, env_time, i):
        """Updates member variables about content arrival rate

        :param env_time: Time in environment
        :param i: Content ID
        """

        self._arrival_nums[i] += 1
        self._total_experience_duration += env_time - self._prev_env_time
        if self._arrival_rate_estimate_type == 'moving-average':
            lambda_ = 1. / (env_time - self._prev_env_time)
            self._lambdas[i] = (1. - self._lr_arrival_rate) * self._lambdas[i] + self._lr_arrival_rate * lambda_
        else:   # When self._arrival_stats_estimate_type == 'total-average':
            self._lambdas[i] = float(self._arrival_nums[i]) / self._total_experience_duration

    @property
    def ws(self):
        return self._ws

    @property
    def ss(self):
        return self._ss

    @property
    def n(self):
        return self._n

    @property
    def utility_function(self):
        return self._u
