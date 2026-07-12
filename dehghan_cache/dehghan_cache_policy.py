"""
Dehghan's utility maximization-based network caching policy for controlling time-to-live (TTL) value of each contents
in a network cache. This policy also supports Panigrahy's hit rate based cache utility maximization. It is implemented
based on following references:
1. M. Dehghan et al., "A utility optimization approach to network cache design," IEEE/ACM Trans. Netw., vol. 27, no. 3,
pp. 1013-1027, May 2019 (Earlier version of the paper is presented in IEEE INFOCOM 2016).
2. N. K. Panigrahy et al., "Hit rate vs. hit probability based cache utility maximization," ACM SIGMETRICS Performance
Evaluation Review, vol. 45, no. 2, pp. 21-23, Sept. 2017.
"""

# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

import gymnasium as gym
import h5py
import json
import logging
import math
import numpy as np

from dehghan_cache.cost_function import compute_c, compute_c_prime
from ray.rllib.policy.policy import Policy
from ray.rllib.policy.sample_batch import SampleBatch
from ray.rllib.utils.annotations import DeveloperAPI, override
from scipy import optimize


logger = logging.getLogger(__name__)


def validate_policy_config(config: dict):
    """Validate and normalize policy-level configuration in place.

    Lowercases enum-valued fields, falls back to defaults for invalid values, and
    enforces the fifo<->non-reset / lru<->reset pairing. Called at the start of
    DehghanCachePolicy.__init__ so a plain-dict config is always validated (BUG-4).
    Deliberately does NOT touch RLlib rollout/batch settings (those stay in
    dehghan_cache_agent.validate_config; see status.md D6/BUG-4).
    """
    config['alg_type'] = config['alg_type'].lower()
    config['utility_type'] = config['utility_type'].lower()
    config['utility_config']['input'] = config['utility_config']['input'].lower()
    config['c_type'] = config['c_type'].lower()
    config['w_preprocess_type'] = config['w_preprocess_type'].lower()
    config['arrival_stats_type'] = config['arrival_stats_type'].lower()
    config['arrival_stats_config']['estimate_type'] = config['arrival_stats_config']['estimate_type'].lower()
    if config['alg_type'] not in ['primal', 'dual', 'primal-dual']:
        logger.info('Algorithm type is invalid. Setting default one: primal-dual.')
        config['alg_type'] = 'primal-dual'
    if config['utility_type'] not in ['fifo', 'lru', 'beta-fairness']:
        logger.info('Utility function type is invalid. Setting default one: beta-fairness.')
        config['utility_type'] = 'beta-fairness'
    if config['utility_config']['input'] not in ['hit-probability', 'hit-rate']:
        logger.info('Utility function input is invalid. Setting default one: hit-probability.')
        config['utility_config']['input'] = 'hit-probability'
    if config['utility_config']['w_norm'] < 0:
        logger.info('Weight normalization value is invalid. Setting default one: 0.')
        config['utility_config']['w_norm'] = 0.
    if config['c_type'] not in ['linear', 'square', 'cubic', 'exponential', 'exp']:
        logger.info('Cost function type is invalid. Setting default one: linear.')
        config['c_type'] = 'linear'
    if config['w_preprocess_type'] not in ['none', 'lambda-as-w', 'lambda-weighted']:
        logger.info('Weight preprocessing type is invalid. Setting default one: none.')
        config['w_preprocess_type'] = 'none'
    if config['arrival_stats_type'] not in ['inter-arrival-time', 'arrival-rate', 'zipf']:
        logger.info('Arrival statistics type is invalid. Setting default one: inter-arrival-time.')
        config['arrival_stats_type'] = 'inter-arrival-time'
    if config['arrival_stats_config']['estimate_type'] not in ['total-average', 'moving-average', 'unbiased-sampling']:
        logger.info('Arrival statistics estimate type is invalid. Setting default one: total-average.')
        config['arrival_stats_config']['estimate_type'] = 'total-average'
    if config['utility_type'] == 'fifo' and config['is_reset']:
        logger.info('FIFO utility function should be used with non-reset TTL cache. Setting non-reset TTL mode.')
        config['is_reset'] = False
    if config['utility_type'] == 'lru' and not config['is_reset']:
        logger.info('LRU utility function should be used with reset TTL cache. Setting reset TTL mode.')
        config['is_reset'] = True


class DehghanCachePolicy(Policy):
    """class that implements Dehghan's utility maximization-based caching algorithm as a RLlib policy
    """

    @DeveloperAPI
    def __init__(self, observation_space: gym.Space, action_space: gym.Space, config: dict):
        """Constructor of Dehghan's TTL Cache policy object

        :param observation_space: Observation space of environments
        :param action_space: Action space of environments
        :param config: Dictionary that includes configuration parameters
        """

        # BUG-4: validate/normalize the plain-dict config up front. The Policy is the
        # single gate that always receives a plain dict, so enum lowercasing,
        # invalid-value fallbacks and the fifo/lru<->is_reset pairing run here (the old
        # validate_config was never called). RLlib batch forcing stays in the agent.
        validate_policy_config(config)

        # Number of indentation of JSON document for checkpoint
        self._checkpoint_json_indent = config['checkpoint_json_indent']

        self._is_reset = config['is_reset']     # Whether the cache policy is reset or non-reset

        # Type of gradient update algorithm: 'primal', 'dual', and 'primal-dual'. Default is 'primal-dual'
        self._alg_type = config['alg_type']

        # Type of utility function: 'beta-fairness', 'fifo', and 'lru'. Default is 'beta-fairness'
        self._utility_type = config['utility_type']

        # Input value of utility function: 'hit-probability' and 'hit-rate'. Default is 'hit-probability'
        self._utility_input = config['utility_config']['input']

        # Fairness parameter of utility function (See the beginning of Section V in the ref. 1)
        self._beta = config['utility_config']['beta']

        # Value for normalizing weights when calculating the inverse of derivative of utility function. A proper weight
        # normalization improves the convergence speed of online stochastic gradient control. If this value is set as
        # 10, the weights are normalized so that the sum of weights becomes 10 in calculating the inverse of derivative
        # of utility function. 0 means 'no-normalization'.
        self._w_norm = config['utility_config']['w_norm']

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

        self._ws = np.ones(shape=(self._n,), dtype=np.float64) * config['w_0']        # Content weight vector
        self._ss = np.ones(shape=(self._n,), dtype=np.float64) * config['s_0']        # Content size vector
        self._hs = np.zeros(shape=(self._n,), dtype=np.float64)                       # Hit probability vector
        self._rs = np.zeros(shape=(self._n,), dtype=np.float64)                       # Hit rate vector
        self._ts = np.ones(shape=(self._n,), dtype=np.float64) * config['t_0']        # TTL vector
        self._ks = np.ones(shape=(self._n,), dtype=np.float64) * config['lr_k']       # TTL update rate vector
        self._b = config['b_0']                                                     # Initial cache size
        self._b_star = self._b                                                      # Cache size

        # Type of cost for extra storage: 'linear', 'cubic', 'square', and 'exponential' ('exp'). Default is 'linear'
        self._c_type = config['c_type']

        self._c_coeff = config['c_coeff']   # Coefficient of cost function for extra storage
        self._gamma = config['lr_gamma']    # Update rate for Lagrange multiplier (See Section VII in the ref. 1)

        # Type of weight preprocessing: 'none', 'lambda-as-w', and 'lambda-weighted'. 'none' means that weight is used
        # as it is received from environment. 'lambda-as-w' means that arrival rate is used as weight instead of the one
        # received from environment. 'lambda-weighted' means that weight is re-weighted by arrival rate. In short,
        # w = lambda * w. Default is 'none'
        self._w_preprocess_type = config['w_preprocess_type']

        self._is_elastic_b = config['is_elastic_b']     # Whether cache size is elastic or not

        # Cache size update interval. 0 means that cache size is updated for each action
        self._b_update_interval = config['b_update_interval']

        # Type of arrival rate (lambda) statistics: 'inter-arrival-time', 'arrival-rate', and 'zipf'.
        # 'inter-arrival time' means that lambda is indirectly estimated by estimating the average of inter-arrival
        # time. 'arrival-rate' means that lambda is directly  estimated by dividing the number of arrivals by time.
        # 'zipf' means that lambda follows Zipf distribution with 1 / i^{z} where i is content ID and z is skewness
        # parameter. Default is 'inter-arrival-time'
        self._arrival_stats_type = config['arrival_stats_type']

        self._arrival_stats_estimate_type = config['arrival_stats_config']['estimate_type']
        self._lr_arrival_stats = config['arrival_stats_config']['lr']
        self._z = config['arrival_stats_config']['z']
        self._brute_margin = config['brute_margin']

        # Lagrange multiplier (See Section IV in the ref. 1). It is same as eta in Eq. (5) in Section IV in the ref. 2
        self._alpha = 0.

        self._prev_env_time = 0.                                # Previous decision making time in environment
        # BUG-1: -1.0 marks "no arrival observed yet", so the first request of a
        # content (and of each episode) is skipped instead of producing a spurious
        # inter-arrival sample.
        self._last_arrival_times = np.full(self._n, -1.0)       # Last arrival time vector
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
        if self._w_preprocess_type == 'lambda-as-w' or self._w_preprocess_type == 'lambda-weighted':
            # Set _ws[i] as zero if we use arrival rate as weight or re-weight ws by arrival rate
            self._ws = self._ws * 0.

        self._compute_action = {    # Dictionary for branching in self._compute_actions()
            'primal': lambda env_time, i, hit: self._compute_action_primal(env_time, i),
            'dual': lambda env_time, i, hit: self._compute_action_dual(env_time, i),
            'primal-dual': lambda env_time, i, hit: self._compute_action_primal_dual(env_time, i, hit)
        }
        self._ws[0] = self._ss[0] = self._hs[0] = self._rs[0] = self._ts[0] = self._ks[0] = 0.
        self._w_sum = np.sum(self._ws)
        super().__init__(observation_space, action_space, config)

    @override(Policy)
    def compute_actions(self, obs_batch: list or np.ndarray,
                        state_batches: list or np.ndarray = None,
                        prev_action_batch: list or np.ndarray = None,
                        prev_reward_batch: list or np.ndarray = None,
                        info_batch: list = None,
                        episodes: list = None,
                        explore: bool = None,
                        timestep: int = None,
                        **kwargs) -> tuple:
        """Computes actions for given batch of observations. The explanation of the parameters and return are copied
        from ray.rllib.policy.policy module

        :param obs_batch: Batch of observations
        :param state_batches: List of RNN state input batches, if any
        :param prev_action_batch: Batch of previous action values
        :param prev_reward_batch: Batch of previous reward
        :param info_batch: Batch of info objects
        :param episodes: MultiAgentEpisode for each obs in obs_batch. This provides access to all of the internal
        episode state, which may be useful for model-based or multiagent algorithms.
        :param explore: Whether to pick an exploitation or exploration action
        (default: None -> use self.config['explore'])
        :param timestep: The current (sampling) time step.
        :return: Tuple that includes actions, state_outs, and info.
        actions (np.ndarray): Batch of output actions, with shape like [BATCH_SIZE, ACTION_SHAPE]
        state_outs (np.ndarray): list of RNN state output batches, if any, with shape like [STATE_SIZE, BATCH_SIZE]
        info (dict): dictionary of extra feature batches, if any, with shape like {"f1": [BATCH_SIZE, ...],
        "f2": [BATCH_SIZE, ...]}
        """
        logger.info(f"Computing actions for batch of size {len(obs_batch)}")
        actions_ = []
        # Handle case where info_batch might be None
        if info_batch is None:
            info_batch = [{}] * len(obs_batch)
        for obs, info in zip(obs_batch, info_batch):
            env_time = obs[0]
            i = int(obs[1])
            w = obs[2]
            s = obs[3]
            r = obs[4]
            hit = obs[5] == 1.
            self._update_arrival_stats(env_time, i, r)
            lambda_ = self._estimate_lambda(i)
            if self._w_preprocess_type == 'lambda-as-w':
                self._ws[i] = lambda_
            elif self._w_preprocess_type == 'lambda-weighted':
                self._ws[i] = lambda_ * w
            else:
                self._ws[i] = w
            self._ss[i] = s
            self._w_sum = np.sum(self._ws)
            t, b_star = self._compute_action[self._alg_type](env_time, i, hit=hit)
            actions_.append((t, self._b_star))
        # Return actions in the format expected by RLlib (batched format).
        # For Tuple action spaces, RLlib accepts a tuple of np.ndarrays, each with leading batch dimension.
        if len(actions_) > 0:
            ttl_values = np.array([a[0] for a in actions_], dtype=np.float64)
            cache_size_values = np.array([a[1] for a in actions_], dtype=np.int64)
            actions = (ttl_values, cache_size_values)
        else:
            # Default actions (empty batch) - keep batch dimension consistent (0,)
            actions = (np.array([], dtype=np.float64), np.array([], dtype=np.int64))
        return actions, [], {}

    @override(Policy)
    def learn_on_batch(self, sample_batch: list):
        """Conducts gradient method to update TTL that corresponds to observation in sample batch

        :param sample_batch: List of SampleBatch objects
        :return: Dictionary of extra metadata about learning
        """

        # Handle different sample batch formats
        logger.debug(f"DehghanCachePolicy learn_on_batch")
        try:
            observations = sample_batch[SampleBatch.CUR_OBS]
        except KeyError:
            # Handle multi-agent batch structure
            if hasattr(sample_batch, 'policy_batches'):
                # Get the first policy's batch
                policy_id = list(sample_batch.policy_batches.keys())[0]
                policy_batch = sample_batch.policy_batches[policy_id]
                observations = policy_batch[SampleBatch.CUR_OBS]
            else:
                # Debug: print available information
                print(f"Sample batch type: {type(sample_batch)}")
                print(f"Sample batch attributes: {dir(sample_batch)}")
                if hasattr(sample_batch, 'keys'):
                    print(f"Available keys: {list(sample_batch.keys())}")
                return {}
        
        for obs in observations:
            self._learn_one_step(obs)
        # Alpha: one update per batch (Section VII). Otherwise 200k identical updates per episode would
        # make alpha += 200k*gamma*(b_c-b) and blow up. LR_GAMMA is now "per batch" (e.g. 1e-3 ~ 1e-2).
        if self._alg_type != 'primal':
            b = self._b_star
            b_c = np.sum(self._ss * self._hs)
            alpha = self._alpha
            self._alpha = max(0., alpha + self._gamma * (b_c - b))
        return {}

    @override(Policy)
    def get_weights(self) -> tuple:
        """Returns model weights (current state values of control algorithm)

        :return: Tuple of current state vectors of contents (_ws, _ss, _hs, _rs, _ts, _ks), cache size (_b), and
        lagrange multiplier (_alpha)
        """

        return self._ws, self._ss, self._hs, self._rs, self._ts, self._ks, self._b, self._b_star, self._alpha

    @override(Policy)
    def set_weights(self, weights: tuple):
        """Sets model weights (current state values of control algorithm)

        :param weights: Tuple of current state vectors of contents (_ws, _ss, _hs, _ts, _ks), initial cache size (_b),
        cache size (_b_star) and Lagrange multiplier (_alpha)
        """

        self._ws = weights[0]
        self._ss = weights[1]
        self._hs = weights[2]
        self._rs = weights[3]
        self._ts = weights[4]
        self._ks = weights[5]
        self._b = weights[6]
        self._b_star = weights[7]
        self._alpha = weights[8]

    @override(Policy)
    def export_model(self, export_dir: str):
        """Exports policy as HDF5 file to local directory for serving

        :param export_dir: Local writable directory
        """

        with h5py.File(export_dir, 'w') as f:
            f['/dehghan_cache_policy/ws'] = self._ws
            f['/dehghan_cache_policy/ss'] = self._ss
            f['/dehghan_cache_policy/hs'] = self._hs
            f['/dehghan_cache_policy/rs'] = self._rs
            f['/dehghan_cache_policy/ts'] = self._ts
            f['/dehghan_cache_policy/ks'] = self._ks
            f['/dehghan_cache_policy/b'] = self._b
            f['/dehghan_cache_policy/b_star'] = self._b_star
            f['/dehghan_cache_policy/alpha'] = self._alpha
            f['/dehghan_cache_policy'].attrs['checkpoint_json_indent'] = self._checkpoint_json_indent
            f['/dehghan_cache_policy'].attrs['is_reset'] = self._is_reset
            f['/dehghan_cache_policy'].attrs['alg_type'] = self._alg_type
            f['/dehghan_cache_policy'].attrs['utility_type'] = self._utility_type
            f['/dehghan_cache_policy'].attrs['utility_config/input'] = self._utility_input
            f['/dehghan_cache_policy'].attrs['utility_config/beta'] = self._beta
            f['/dehghan_cache_policy'].attrs['epsilon'] = self._epsilon
            f['/dehghan_cache_policy'].attrs['n'] = self._n
            f['/dehghan_cache_policy'].attrs['c_type'] = self._c_type
            f['/dehghan_cache_policy'].attrs['c_coeff'] = self._c_coeff
            f['/dehghan_cache_policy'].attrs['lr_gamma'] = self._gamma
            f['/dehghan_cache_policy'].attrs['w_preprocess_type'] = self._w_preprocess_type
            f['/dehghan_cache_policy'].attrs['is_elastic_b'] = self._is_elastic_b
            f['/dehghan_cache_policy'].attrs['b_update_interval'] = self._b_update_interval
            f['/dehghan_cache_policy'].attrs['arrival_stats_type'] = self._arrival_stats_type
            f['/dehghan_cache_policy'].attrs['arrival_stats_config/estimate_type'] = self._arrival_stats_estimate_type
            f['/dehghan_cache_policy'].attrs['arrival_stats_config/lr'] = self._lr_arrival_stats
            f['/dehghan_cache_policy'].attrs['arrival_stats_config/z'] = self._z
            if self._arrival_stats_type == 'arrival-rate' or self._arrival_stats_type == 'zipf':
                f['/dehghan_cache_policy'].attrs['lambdas'] = self._lambdas
            if self._arrival_stats_type == 'inter-arrival-time' or self._arrival_stats_type == 'arrival-rate':
                f['/dehghan_cache_policy'].attrs['arrival_nums'] = self._arrival_nums
            if self._arrival_stats_type == 'arrival-rate':
                f['/dehghan_cache_policy'].attrs['total_experience_duration'] = self._total_experience_duration
            elif self._arrival_stats_type == 'inter-arrival-time':
                f['/dehghan_cache_policy'].attrs['taus'] = self._taus
                f['/dehghan_cache_policy'].attrs['tau_sums'] = self._tau_sums

    @override(Policy)
    def export_checkpoint(self, export_dir: str):
        """Exports policy as JSON document to local directory for serving

        :param export_dir: Local writable directory
        """

        is_filtered = list(filter(lambda i: self._ts[i] > 0, range(0, self._n)))
        checkpoint = {'is': [str(i) for i in is_filtered],
                      'ws': [str(self._ws[i]) for i in is_filtered],
                      'ss': [str(self._ss[i]) for i in is_filtered],
                      'hs': [str(self._hs[i]) for i in is_filtered],
                      'rs': [str(self._rs[i]) for i in is_filtered],
                      'ts': [str(self._ts[i]) for i in is_filtered],
                      'ks': [str(self._ks[i]) for i in is_filtered],
                      'b': str(self._b),
                      'b_star': str(self._b_star),
                      'alpha': str(self._alpha),
                      'checkpoint_json_ident': str(self._checkpoint_json_indent),
                      'is_reset': str(self._is_reset),
                      'alg_type': self._alg_type,
                      'utility_type': self._utility_type,
                      'utility_input': self._utility_input,
                      'beta': str(self._beta),
                      'epsilon': str(self._epsilon),
                      'n': str(self._n),
                      'c_type': self._c_type,
                      'c_coeff': str(self._c_coeff),
                      'lr_gamma': str(self._gamma),
                      'w_preprocess_type': str(self._w_preprocess_type),
                      'is_elastic_b': str(self._is_elastic_b),
                      'b_update_interval': str(self._b_update_interval),
                      'arrival_stats_type': str(self._arrival_stats_type),
                      'arrival_stats_estimate_type': str(self._arrival_stats_estimate_type),
                      'lr_arrival_stats': str(self._lr_arrival_stats),
                      'z': str(self._z)}
        # numpy arrays/scalars are not JSON-serializable; convert to native Python.
        if self._arrival_stats_type == 'arrival-rate' or self._arrival_stats_type == 'zipf':
            checkpoint['lambdas'] = np.asarray(self._lambdas).tolist()
        if self._arrival_stats_type == 'inter-arrival-time' or self._arrival_stats_type == 'arrival-rate':
            checkpoint['arrival_nums'] = np.asarray(self._arrival_nums).tolist()
        if self._arrival_stats_type == 'arrival-rate':
            checkpoint['total_experience_duration'] = np.asarray(self._total_experience_duration).tolist()
        elif self._arrival_stats_type == 'inter-arrival-time':
            checkpoint['taus'] = np.asarray(self._taus).tolist()
            checkpoint['tau_sums'] = np.asarray(self._tau_sums).tolist()
        with open(export_dir, 'w') as f:
            json.dump(checkpoint, f, indent=self._checkpoint_json_indent)

    @override(Policy)
    def import_model_from_h5(self, import_file: str):
        """Imports policy from local HDF5 file

        :param import_file: Local readable file
        """

        with h5py.File(import_file, 'r') as f:
            self._ws = f['/dehghan_cache_policy/ws'][:]
            self._ss = f['/dehghan_cache_policy/ss'][:]
            self._hs = f['/dehghan_cache_policy/hs'][:]
            self._rs = f['/dehghan_cache_policy/rs'][:]
            self._ts = f['/dehghan_cache_policy/ts'][:]
            self._ks = f['/dehghan_cache_policy/ks'][:]
            self._b = f['/dehghan_cache_policy/b'][()]
            self._b_star = f['/dehghan_cache_policy/b_star'][()]
            self._alpha = f['/dehghan_cache_policy/alpha'][()]
            self._checkpoint_json_indent = f['/dehghan_cache_policy'].attrs['checkpoint_json_indent']
            self._is_reset = f['/dehghan_cache_policy'].attrs['is_reset']
            self._alg_type = f['/dehghan_cache_policy'].attrs['alg_type']
            self._utility_type = f['/dehghan_cache_policy'].attrs['utility_type']
            self._utility_input = f['/dehghan_cache_policy'].attrs['utility_config/input']
            self._beta = f['/dehghan_cache_policy'].attrs['utility_config/beta']
            self._epsilon = f['/dehghan_cache_policy'].attrs['epsilon']
            self._n = f['/dehghan_cache_policy'].attrs['n']
            self._c_type = f['/dehghan_cache_policy'].attrs['c_type']
            self._c_coeff = f['/dehghan_cache_policy'].attrs['c_coeff']
            self._gamma = f['/dehghan_cache_policy'].attrs['lr_gamma']
            self._w_preprocess_type = f['/dehghan_cache_policy'].attrs['w_preprocess_type']
            self._is_elastic_b = f['/dehghan_cache_policy'].attrs['is_elastic_b']
            self._b_update_interval = f['/dehghan_cache_policy'].attrs['b_update_interval']
            self._arrival_stats_type = f['/dehghan_cache_policy'].attrs['arrival_stats_type']
            self._arrival_stats_estimate_type = f['/dehghan_cache_policy'].attrs['arrival_stats_config/estimate_type']
            self._lr_arrival_stats = f['/dehghan_cache_policy'].attrs['arrival_stats_config/lr']
            self._z = f['/dehghan_cache_policy'].attrs['arrival_stats_config/z']
            if self._arrival_stats_type == 'arrival-rate' or self._arrival_stats_type == 'zipf':
                self._lambdas = f['/dehghan_cache_policy'].attrs['lambdas']
            if self._arrival_stats_type == 'inter-arrival-time' or self._arrival_stats_type == 'arrival-rate':
                self._arrival_nums = f['/dehghan_cache_policy'].attrs['arrival_nums']
            if self._arrival_stats_type == 'arrival-rate':
                self._total_experience_duration = f['/dehghan_cache_policy'].attrs['total_experience_duration']
            elif self._arrival_stats_type == 'inter-arrival-time':
                self._taus = f['/dehghan_cache_policy'].attrs['taus']
                self._tau_sums = f['/dehghan_cache_policy'].attrs['tau_sums']
            self._compute_action = {  # Dictionary for branching in self._compute_actions()
                'primal': lambda env_time, i, hit: self._compute_action_primal(env_time, i),
                'dual': lambda env_time, i, hit: self._compute_action_dual(env_time, i),
                'primal-dual': lambda env_time, i, hit: self._compute_action_primal_dual(env_time, i, hit)
            }
            self._prev_env_time = 0.

    @override(Policy)
    def compute_gradients(self, postprocessed_batch):
        """Computes gradients against a batch of experiences.

        Either this or learn_on_batch() must be implemented by subclasses.

        Returns:
            grads (list): List of gradient output values
            info (dict): Extra policy-specific values
        """

        pass

    @override(Policy)
    def apply_gradients(self, gradients):
        """Applies previously computed gradients.

        Either this or learn_on_batch() must be implemented by subclasses.
        """

        pass

    @override(Policy)
    def compute_log_likelihoods(self, actions, obs_batch, state_batches=None, prev_action_batch=None,
                                prev_reward_batch=None):
        """Computes the log-prob/likelihood for a given action and observation.

        Args:
            actions (Union[List,np.ndarray]): Batch of actions, for which to
                retrieve the log-probs/likelihoods (given all other inputs:
                obs, states, ..).
            obs_batch (Union[List,np.ndarray]): Batch of observations.
            state_batches (Optional[list]): List of RNN state input batches,
                if any.
            prev_action_batch (Optional[List,np.ndarray]): Batch of previous
                action values.
            prev_reward_batch (Optional[List,np.ndarray]): Batch of previous
                rewards.

        Returns:
            log-likelihoods (np.ndarray): Batch of log probs/likelihoods, with
                shape: [BATCH_SIZE].
        """
        logger.info(f"Computing log-likelihoods for batch of size {len(actions)}")
        pass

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

    def h(self, i):
        """Returns hit probability of content i

        :param i: Content ID
        :return: Hit probability of content i
        """

        return self._hs[i]

    def r(self, i):
        """Returns hit rate of content i

        :param i: Content ID
        :return: Hit rate of content i
        """

        return self._rs[i]

    def t(self, i):
        """Returns TTL of content i

        :param i: Content ID
        :return: TTL of content i
        """

        return self._ts[i]

    def k(self, i):
        """Returns primal algorithm learning rate of content i

        :param i: Content ID
        :return: primal algorithm learning of content i
        """

        return self._ks[i]

    def _compute_action_primal(self, env_time, i) -> tuple:
        """Controls TTL value of content i and cache size by obtaining the primal solution of Eq. (9) in the ref. 1

        :param env_time: Current time in environment
        :param i: Content ID
        :return: Tuple of TTL for content i and cache size
        """
        logger.info(f"Computing action for content {i} at time {env_time}")
        s = self._ss[i]
        h = self._hs[i]
        r = self._rs[i]
        t = self._ts[i]
        k = self._ks[i]
        x = h if self._utility_input == 'hit-probability' else r

        # Derivative of utility for content i (See the beginning of Section V of the ref.)
        u_prime = self._u.compute_u_prime(i, x)

        b_c = np.sum(self._ss * self._hs)   # model expected occupancy (B_curr proxy, D1)

        # Derivative of cost for extra cache storage (See Section VII-B of the ref. 1).
        # BUG-2: use current-occupancy feedback C'(B_curr - B), not C'(B* - B). With
        # C'(B* - B), a fixed cache (b_star == b) gives C'(0) = const, which removes the
        # occupancy feedback entirely and breaks the hard-constraint primal update.
        # NOTE: compute_c_prime applies max(0, .), so a 'linear' cost degenerates in the
        # primal path (C' becomes the constant c_coeff, equilibrium U'(h) = s * c_coeff,
        # independent of occupancy). Use 'square'/'cubic'/'exp' cost for primal runs.
        c_prime = self._compute_c_prime(b_c - self._b)

        # Gradient ascent control (See Section VII-B of the ref. 1)
        # Ensure TTL is always positive and reasonable
        new_ttl = t + k * (u_prime - s * c_prime)
        self._ts[i] = max(0.1, new_ttl)  # Minimum TTL of 0.1 to avoid numerical issues

        self._hs[i] = self._compute_h(i)  # Hit probability of content i
        # Hit rate r_i = lambda_i * h_i (matches _compute_action_dual, r = lambda_ * h)
        self._rs[i] = self._estimate_lambda(i) * self._hs[i]
        return self._ts[i], self._b_star

    def _compute_action_dual(self, env_time, i):
        """Controls TTL value of content i and cache size by obtaining the dual solution of Eq. (3) in the ref.

        :param env_time: Current time in environment
        :param i: Content ID
        :return: Tuple of TTL for content i and cache size
        """

        s = self._ss[i]
        lambda_ = self._estimate_lambda(i)
        alpha = self._alpha  # Lagrange multiplier of the dual problem of Eq. (3) in the ref.
        if self._utility_input == 'hit-probability':
            # Inverse of derivative of utility function (See Eq. (5) and Section V of the ref. 1)
            h = self._u.compute_u_prime_inverse(i, alpha * s)

            r = lambda_ * h
        else:
            # Inverse of derivative of utility function (See and Section IV of the ref. 2)
            r = self._u.compute_u_prime_inverse(i, alpha * s / lambda_)

            h = r / lambda_

        # Defensive codes for avoiding the cases when h > 1 or r > lambda_
        self._hs[i] = h = np.clip(np.array(h), 0., 1.).item()
        self._rs[i] = r = np.clip(np.array(r), 0., 1. * lambda_).item()

        # Defensive codes for avoiding the cases 1 - h == 0
        h = np.clip(np.array(h), 0., 1. - self._epsilon).item()

        if self._is_reset:  # Update of t_{i} (See Eq. (15) in Section VII-A of the ref. 1)
            new_ttl = -1. / lambda_ * math.log(1. - h)
            self._ts[i] = max(0.1, new_ttl)  # Minimum TTL of 0.1
        else:
            new_ttl = -1. / lambda_ * (1. - 1. / (1. - h))
            self._ts[i] = max(0.1, new_ttl)  # Minimum TTL of 0.1
        return self._ts[i], self._b_star

    def _compute_action_primal_dual(self, env_time, i, hit) -> tuple:
        #print(f"dehghan_cache_policy.py: DehghanCachePolicy._compute_action_primal_dual()")
        """Controls TTL value of content i and cache size by obtaining the primal-dual solution of Eq. (3) or Eq. (9)
        in the ref.

        :param env_time: Current time in environment
        :param i: Content ID
        :param hit: Whether the requested content i is hit or missed in cache
        :return: Tuple of TTL for content i and cache size
        """

        s = self._ss[i]
        t = self._ts[i]
        alpha = self._alpha  # Lagrange multiplier of the dual problem of Eq. (3) in the ref. 1.
        lambda_ = self._estimate_lambda(i)
        if self._utility_input == 'hit-probability':
            delta = self._u.compute_u_prime_inverse(i, alpha * s)
        else:
            delta = self._u.compute_u_prime_inverse(i, alpha * s / lambda_) / lambda_
        if hit:  # Gradient ascent control for t_{i} (See Eq. (16) in the ref.)
            new_ttl = t - (1. - delta)
            self._ts[i] = max(0.1, new_ttl)  # Minimum TTL of 0.1
            # self._ts[i] = t - (alpha * self._ss[i] - lambda_) / max(alpha * self._ss[i], self._epsilon)
        else:
            new_ttl = t + delta
            self._ts[i] = max(0.1, new_ttl)  # Minimum TTL of 0.1
            # self._ts[i] = t + lambda_ / max(alpha * self._ss[i], self._epsilon)
        self._hs[i] = self._compute_h(i)    # Hit probability of content i
        return self._ts[i], self._b_star

    def _learn_one_step(self, obs):
        """Updates cache size and Lagrange multiplier alpha. Alpha is learned through the gradient ascent algorithm in
        Section VII-A and VII-C of the ref.

        Note: Alpha update is done only once per batch in learn_on_batch() to avoid 200k identical updates per
        episode (which would make alpha explode for any reasonable per-step gamma). So we skip alpha update here.
        """
        env_time = obs[0]
        if self._is_elastic_b:
            if (self._b_update_interval == 0. or (int(env_time / self._b_update_interval) -
                                                  int(self._prev_env_time / self._b_update_interval) >= 1.)):
                self._b_star = self._compute_b_star()   # Updates cache size by solving Eq. (10) in the ref. 1
        # Alpha update moved to learn_on_batch: once per batch (see comment there)
        self._prev_env_time = env_time

    def _compute_h(self, i: int) -> float:
        """Computes hit probability of content i

        :param i: Content ID
        :return: Hit probability
        """

        t = self._ts[i]
        lambda_ = self._estimate_lambda(i)      # Estimation of lambda_{i} (See Section VII-D in the ref. 1)
        if self._is_reset:
            h = 1. - math.exp(-lambda_ * t)     # Eq. (2) in the ref. 1.
        else:
            h = 1. - 1. / (1. + lambda_ * t)    # Eq. (1) in the ref. 1.
        return h

    def _compute_c_prime(self, x: float) -> float:
        print(f"dehghan_cache_policy.py: DehghanCachePolicy._compute_c_prime()")
        """Computes derivative of cost for extra caching storage (See Section IV-B of the ref.). We defined four types
        of cost functions: Linear, square, cubic, and exponential

        :param x: Size of extra caching storage
        :return: Derivative of cost function for extra caching storage usage x
        """

        return compute_c_prime(self._c_type, self._c_coeff, x)

    def _compute_b_star(self) -> float:
        print(f"dehghan_cache_policy.py: DehghanCachePolicy._compute_b_star()")
        """Computes elastic cache size by solving Eq. (10) in the reference. The Eq. (10) is solved by a fixed point
        iteration

        :return: Elastic cache size (fixed point solution B^{*} of Eq. (10) in the ref.)
        """

        if self._utility_type == 'beta-fairness' and self._beta == 0.:
            n = len(self._ws)
            if self._c_type == 'linear':
                is_ordered = sorted(range(1, n), key=lambda i: self._ws[i] / self._ss[i], reverse=True)
                b_star = 0.
                for i_ in is_ordered:
                    if self._ws[i_] / self._ss[i_] >= self._c_coeff:
                        b_star += self._ss[i_]
                    else:
                        break
                if b_star < self._b:
                    b_star = self._b
            else:
                b_max = float(n - 1)

                def f(b_star_):
                    is_ordered_ = sorted(range(1, n), key=lambda i: self._ws[i] / self._ss[i], reverse=True)
                    sum_u = 0.
                    sum_s = 0.
                    c = compute_c(self._c_type, self._c_coeff, b_star_ - self._b)
                    for i__ in zip(is_ordered_):
                        s = self._ss[i__]
                        if sum_s + s <= b_star_:
                            sum_u += self._ws[i__]
                            sum_s += s
                        elif sum_s < self._b:
                            sum_u += self._ws[i__] * (self._b - sum_s) / s
                        else:
                            break
                    return -1. * (sum_u - c)

                res = optimize.minimize_scalar(f, bounds=[self._b, b_max], method='bounded')
                b_star_0 = round(float(res.x))
                b_star_l = max(b_star_0 - float(self._brute_margin), self._b)
                b_star_u = min(b_star_0 + float(self._brute_margin), b_max)
                b_star = optimize.brute(f, ranges=(slice(b_star_l, b_star_u, 1.),), finish=None)
            return b_star

        def f(b_star_: float) -> float:  # Eq. (10) in the ref.
            return sum([self._ss[i] *
                        self._u.compute_u_prime_inverse(i, self._ss[i] * self._compute_c_prime(b_star_ - self._b))
                        for i in range(1, self._n)])

        b_star = optimize.fixed_point(f, self._b)  # Solves b_star = f(b_star) through a fixed point iteration method
        return b_star.item()

    def _estimate_lambda(self, i: int) -> float:
        """Estimates arrival rate of content i based on _taus[i] or _lambdas[i]

        :param i: Content ID
        :return: Arrival rate of content i
        """

        if self._arrival_stats_type == 'inter-arrival-time':
            # Avoids divide-by-zero error by adopting _epsilon as a minimum denominator
            return 1. / max(self._taus[i], self._epsilon)
        else:
            return self._lambdas[i]

    def _update_arrival_stats(self, env_time, i, r):
        """Updates member variables about content arrival statistics

        :param env_time: Time in environment
        :param i: Content ID
        :param r: Remaining TTL of content i in cache
        """

        if env_time < self._prev_env_time:   # episode boundary detected
            self._prev_env_time = 0.
            # Reset last-arrival timestamps so the first request of the new episode
            # is not turned into a spurious inter-arrival sample (BUG-1).
            self._last_arrival_times = np.full(self._n, -1.0)
        if self._arrival_stats_type == 'inter-arrival-time':
            # BUG-1: estimate inter-arrival time from request timestamps, not from
            # (TTL - remaining_ttl). The environment reports remaining_ttl = 0.0 on a
            # miss (never negative; obs Box low=0), so the old `t_i - r` formula fed a
            # meaningless sample on every miss and over-estimated lambda for cold
            # content. Use env_time - last_arrival; skip until a previous timestamp
            # exists (last >= 0). Mathematically equals t-r in the reset/last-request
            # case and covers miss/non-reset naturally (status.md §5 BUG-1).
            last = self._last_arrival_times[i]
            if last >= 0.:
                tau = env_time - last
                self._arrival_nums[i] += 1
                self._tau_sums[i] += tau
                if self._arrival_stats_estimate_type == 'moving-average':
                    self._taus[i] = (1. - self._lr_arrival_stats) * self._taus[i] + self._lr_arrival_stats * tau
                elif self._arrival_stats_estimate_type == 'total-average':
                    self._taus[i] = self._tau_sums[i] / float(self._arrival_nums[i])
                else:  # for self._arrival_stats_estimate_type == 'unbiased-sampling'
                    self._taus[i] = tau
        elif self._arrival_stats_type == 'arrival-rate':
            self._arrival_nums[i] += 1
            self._total_experience_duration += env_time - self._prev_env_time
            if self._arrival_stats_estimate_type == 'moving-average':
                inter_arrival_time = (env_time - self._last_arrival_times[i] if env_time > self._last_arrival_times[i]
                                      else self._epsilon)
                lambda_ = 1. / inter_arrival_time
                self._lambdas[i] = (1. - self._lr_arrival_stats) * self._lambdas[i] + self._lr_arrival_stats * lambda_
            elif self._arrival_stats_estimate_type == 'total-average':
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
    def b(self):
        return self._b

    @property
    def b_star(self):
        return self._b_star

    @property
    def utility_function(self):
        return self._u

    @property
    def w_norm(self):
        return self._w_norm

    @property
    def w_sum(self):
        return self._w_sum
