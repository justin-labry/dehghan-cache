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

        # Fairness parameter of utility function (See the beginning of Section V in the ref.)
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

        self._ws = np.ones(shape=(self._n,), dtype=np.float) * config['w']      # Content weight vector
        self._ss = np.ones(shape=(self._n,), dtype=np.float) * config['s']      # Content size vector

        # Whether if we use arrival rate lambda as weight for each content
        self._is_lambda_as_w = config['is_lambda_as_w']

        # Duration of experience the agent have after initialization. The term 'experience' includes multiple episodes
        self._total_experience_duration = 0.

        self._arrival_nums = np.zeros(shape=(self._n,), dtype=np.int)   # Arrival number vector
        self._lambdas = np.array([0.] * self._n)                        # Arrival rate vector
        self._prev_env_time = 0.                                        # Previous decision making time in environment

        if self._is_lambda_as_w:
            self._ws = self._ws * 0.    # Set _ws[i] as zero if we use arrival rate as weight

        super().__init__(observation_space, action_space, config)

    @override(RandomPolicy)
    def learn_on_batch(self, sample_batch: list):
        """Conducts gradient method to update TTL that corresponds to observation in sample batch

        :param sample_batch: List of SampleBatch objects
        :return: Dictionary of extra metadata about learning
        """

        if self._is_lambda_as_w:
            observations = sample_batch[SampleBatch.CUR_OBS]
            for obs in observations:
                env_time = obs[0]
                i = int(obs[1])
                self._arrival_nums[i] += 1
                self._total_experience_duration += env_time - self._prev_env_time
                self._lambdas[i] = float(self._arrival_nums[i]) / self._total_experience_duration
                if self._is_lambda_as_w:
                    self._ws[i] = self._lambdas[i]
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
