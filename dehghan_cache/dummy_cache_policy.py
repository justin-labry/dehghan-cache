"""Dummy network caching policy that may be useful for performance monitoring-only purpose. For example, we may use this
dummy policy as a passive one that measures the performance of self-act caching environment such as LFU, LRU or FIFO
algorithm case. Of course, the self-act environment will ignore the random actions from dummy policy
"""

# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>


import gymnasium as gym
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
        
        # Value for normalizing weights when calculating the inverse of derivative of utility function
        self._w_norm = config['utility_config']['w_norm']

        self._epsilon = config['epsilon']  # Small instead-of-zero value for avoiding divide-by-zero error
        
        # Add _alpha attribute for compatibility with callbacks
        self._alpha = 0.0  # Default alpha value for dummy policy
        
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

        self._ws = np.ones(shape=(self._n,), dtype=np.float64) * config['w_0']    # Content weight vector
        self._ss = np.ones(shape=(self._n,), dtype=np.float64) * config['s_0']    # Content size vector

        # Type of cost for extra storage: 'linear', 'cubic', 'square', and 'exponential' ('exp'). Default is 'linear'
        self._c_type = config['c_type']

        self._c_coeff = config['c_coeff']   # Coefficient of cost function for extra storage

        # Type of weight preprocessing: 'none', 'lambda-as-w', and 'lambda-weighted'. 'none' means that weight is used
        # as it is received from environment. 'lambda-as-w' means that arrival rate is used as weight instead of the one
        # received from environment. 'lambda-weighted' means that weight is re-weighted by arrival rate. In short,
        # w = lambda * w. Default is 'none'
        self._w_preprocess_type = config['w_preprocess_type']

        self._epsilon = config['epsilon']   # Small instead-of-zero value for avoiding divide-by-zero error

        # Type of arrival rate (lambda) statistics: 'inter-arrival-time', 'arrival-rate', and 'zipf'.
        # 'inter-arrival time' means that lambda is indirectly estimated by estimating the average of inter-arrival
        # time. 'arrival-rate' means that lambda is directly  estimated by dividing the number of arrivals by time.
        # 'zipf' means that lambda follows Zipf distribution with 1 / i^{z} where i is content ID and z is skewness
        # parameter. Default is 'inter-arrival-time'
        self._arrival_stats_type = config['arrival_stats_type']

        self._arrival_stats_estimate_type = config['arrival_stats_config']['estimate_type']
        self._lr_arrival_stats = config['arrival_stats_config']['lr']
        self._z = config['arrival_stats_config']['z']

        # Duration of experience the agent have after initialization. The term 'experience' includes multiple episodes
        self._total_experience_duration = 0.

        self._prev_env_time = 0.                                # Previous decision making time in environment
        self._last_arrival_times = np.array([0.] * self._n)     # Last arrival time vector
        if self._arrival_stats_type == 'arrival-rate':
            # Duration of experience the agent have after initialization. The term 'experience' includes multiple
            # episodes
            self._total_experience_duration = 0.

            self._arrival_nums = np.zeros(shape=(self._n,), dtype=np.int64)   # Arrival number vector
            self._lambdas = np.array([0.] * self._n)                        # Arrival rate vector
        elif self._arrival_stats_type == 'zipf':
            self._lambdas = np.array([0.] + [1. / (float(i) ** self._z) for i in range(1, self._n)])
            self._lambdas = self._lambdas / np.sum(self._lambdas)
        else:
            self._arrival_nums = np.zeros(shape=(self._n,), dtype=np.int64)   # Arrival number vector
            self._taus = np.zeros(shape=(self._n,), dtype=np.float64)         # Mean inter-arrival time vector
            self._tau_sums = np.zeros(shape=(self._n,), dtype=np.float64)     # Inter-arrival time sum vector
            if self._arrival_stats_estimate_type == 'unbiased-sampling':
                self._tau_sums_squared = np.zeros(shape=(self._n,), dtype=np.float64)  # Sum of squared inter-arrival times
        if self._w_preprocess_type == 'lambda-as-w' or self._w_preprocess_type == 'lambda-weighted':
            # Set _ws[i] as zero if we use arrival rate as weight or re-weight ws by arrival rate
            self._ws = self._ws * 0.

        super().__init__(observation_space, action_space, config)

    @override(RandomPolicy)
    def compute_single_action(self, obs, state=None, prev_action=None, prev_reward=None, info=None, input_dict=None, **kwargs):
        """Computes a single action for a single observation.
        
        This method overrides the parent's compute_single_action to handle the numpy.int64 error.
        """
        try:
            # Convert observation to proper format if needed
            if isinstance(obs, np.ndarray):
                obs_list = [obs]
            else:
                obs_list = [obs]
            
            # Use the parent's compute_actions method
            actions, state_outs, info_outs = self.compute_actions(obs_list, state, prev_action, prev_reward, info, **kwargs)
            
            # Return single action
            if len(actions) > 0:
                return actions[0], state_outs, info_outs
            else:
                # Fallback to random action
                return self.action_space.sample(), [], {}
        except Exception as e:
            logger.error(f'Error in compute_single_action: {e}')
            # Fallback to random action
            return self.action_space.sample(), [], {}

    @override(RandomPolicy)
    def learn_on_batch(self, sample_batch):
        """Conducts gradient method to update TTL that corresponds to observation in sample batch

        :param sample_batch: SampleBatch object (single policy batch, not MultiAgentBatch)
        :return: Dictionary of extra metadata about learning
        """

        logger.info(f'learn_on_batch called with type: {type(sample_batch)}')
        
        # In RLlib 2.x, check if this is a valid sample batch with observations
        try:
            if hasattr(sample_batch, 'keys') and SampleBatch.OBS in sample_batch:
                observations = sample_batch[SampleBatch.OBS]
            elif hasattr(sample_batch, 'keys') and SampleBatch.CUR_OBS in sample_batch:
                observations = sample_batch[SampleBatch.CUR_OBS]
            else:
                # Empty batch or no observations
                logger.warning(f'No observations found in sample batch. Type: {type(sample_batch)}, hasattr keys: {hasattr(sample_batch, "keys")}')
                return {}
        except Exception as e:
            logger.error(f'Error accessing sample batch: {e}', exc_info=True)
            return {}
            
        for obs in observations:
            env_time = obs[0]
            i = int(obs[1])
            # For PassiveAgentCache, weight is not provided in observation
            # We use a default weight of 1.0
            w = 1.0
            self._update_arrival_rate(env_time, i)
            lambda_ = self._estimate_lambda(i)
            if self._w_preprocess_type == 'lambda-as-w':
                self._ws[i] = lambda_
            elif self._w_preprocess_type == 'lambda-weighted':
                self._ws[i] = lambda_ * w
            else:
                self._ws[i] = w
            self._prev_env_time = env_time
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

    def _estimate_lambda(self, i: int) -> float:
        """Estimates arrival rate of content i based on _taus[i] or _lambdas[i]

        :param i: Content ID
        :return: Arrival rate of content i
        """

        if self._arrival_stats_type == 'inter-arrival-time':
            if self._arrival_stats_estimate_type == 'unbiased-sampling':
                # Unbiased sampling estimation
                if self._arrival_nums[i] > 1:
                    mean_tau = self._taus[i]
                    var_tau = (self._tau_sums_squared[i] / float(self._arrival_nums[i])) - (mean_tau ** 2)
                    # Avoid divide-by-zero error
                    return 1. / max(mean_tau - var_tau / mean_tau, self._epsilon)
                else:
                    return 1. / max(self._taus[i], self._epsilon)
            else:
                # Avoids divide-by-zero error by adopting _epsilon as a minimum denominator
                return 1. / max(self._taus[i], self._epsilon)
        else:
            return self._lambdas[i]

    def _update_arrival_rate(self, env_time, i):
        """Updates member variables about content arrival rate

        :param env_time: Time in environment
        :param i: Content ID
        """

        if env_time < self._prev_env_time:
            self._prev_env_time = 0.
            self._last_arrival_times = np.array([0.] * self._n)
        if self._arrival_stats_type == 'inter-arrival-time':
            tau = env_time - self._last_arrival_times[i] if env_time > self._last_arrival_times[i] else self._epsilon
            self._arrival_nums[i] += 1
            self._tau_sums[i] += tau
            if self._arrival_stats_estimate_type == 'unbiased-sampling':
                self._tau_sums_squared[i] += tau ** 2
                self._taus[i] = self._tau_sums[i] / float(self._arrival_nums[i])
            elif self._arrival_stats_estimate_type == 'moving-average':
                self._taus[i] = (1. - self._lr_arrival_stats) * self._taus[i] + self._lr_arrival_stats * tau
            else:
                self._taus[i] = self._tau_sums[i] / float(self._arrival_nums[i])
        else:
            self._arrival_nums[i] += 1
            self._total_experience_duration += env_time - self._prev_env_time
            self._lambdas[i] = float(self._arrival_nums[i]) / self._total_experience_duration
        self._last_arrival_times[i] = env_time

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
    
    @property
    def w_norm(self):
        return self._w_norm
