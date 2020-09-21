"""
Dehghan's utility maximization-based network caching policy for controlling time-to-live (TTL) value of each contents
in a network cache. This is implemented based on following reference:
M. Dehghan et al., "A utility optimization approach to network cache design," IEEE/ACM Trans. Netw., vol. 27, no. 3,
pp. 1013-1027, May 2019 (Earlier version of the paper is presented in IEEE INFOCOM 2016).
"""

# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>


import gym
import h5py
import json
import math
import numpy as np

from ray.rllib.policy.policy import Policy
from ray.rllib.policy.sample_batch import SampleBatch
from ray.rllib.utils.annotations import override, DeveloperAPI
from scipy import optimize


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

        # Number of indentation of JSON document for checkpoint
        self._checkpoint_json_indent = config['checkpoint_json_indent']

        self._is_reset = config['is_reset']     # Whether the cache policy is reset or non-reset

        # Type of gradient update algorithm: 'primal', 'dual', and 'primal-dual'. Default is 'primal-dual'
        self._alg_type = config['alg_type']

        # A trick: In the IcarusGym environment, index begins from 1 instead of 0. Thus, we should use index n for n
        # contents
        self._n = config['n'] + 1   # Number of contents

        self._ws = np.ones(shape=(self._n,), dtype=np.float) * config['w']          # Content weight vector
        self._ss = np.ones(shape=(self._n,), dtype=np.float) * config['s']          # Content size vector
        self._hs = np.zeros(shape=(self._n,), dtype=np.float)                       # Hit probability vector
        self._ts = np.ones(shape=(self._n,), dtype=np.float) * config['t_default']  # TTL vector
        self._ks = np.ones(shape=(self._n,), dtype=np.float) * config['lr_k']       # TTL update rate vector
        self._b = config['b_initial']       # Initial cache size

        # Fairness parameter of utility function (See the beginning of Section V in the ref.)
        self._beta = config['beta']

        # Type of cost for extra storage: 'linear', 'cubic', 'square', and 'exponential' ('exp'). Default is 'linear'
        self._c_type = config['c_type']

        self._c_coeff = config['c_coeff']   # Coefficient of cost function for extra storage
        self._gamma = config['lr_gamma']    # Update rate for Lagrange multiplier (See Section VII in the ref.)

        # Whether if we use arrival rate lambda as weight for each content
        self._is_lambda_as_w = config['is_lambda_as_w']

        self._epsilon = config['epsilon']   # Small instead-of-zero value for avoiding divide-by-zero error

        self._alpha = 0                     # Lagrange multiplier (See Section IV in the ref.)

        if self._is_lambda_as_w:
            self._ws = self._ws * 0.        # Set _ws[i] as zero if we use arrival rate as weight

        self._learn_one_step = {
            'primal': lambda i, r, hit: self._learn_one_step_primal(i, r, hit=hit),
            'dual': lambda i, r, hit: self._learn_one_step_dual(i, r, hit=hit),
            'primal-dual': lambda i, r, hit: self._learn_one_step_primal_dual(i, r, hit=hit)
        }
        self._ws[0] = self._ss[0] = self._hs[0] = self._ts[0] = self._ks[0] = 0.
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

        is_ = list(map(lambda obs: int(obs[0]), obs_batch))
        ts = list(map(lambda i: self._ts[i], is_))
        actions = list(map(lambda t: (np.array(t, dtype=np.uint32), np.array(self._b, dtype=np.uint32)), ts))
        return actions, [], {}

    @override(Policy)
    def learn_on_batch(self, sample_batch: list):
        """Conducts gradient method to update TTL that corresponds to observation in sample batch

        :param sample_batch: List of SampleBatch objects
        :return: Dictionary of extra metadata about learning
        """

        observations = sample_batch[SampleBatch.CUR_OBS]
        for obs in observations:
            i = int(obs[0])
            r = obs[1]
            hit = obs[2] == 1.
            if self._is_lambda_as_w:
                self._ws[i] = self._estimate_lambda(i, r)
            self._learn_one_step[self._alg_type](i, r, hit)
        return {}

    @override(Policy)
    def get_weights(self) -> tuple:
        """Returns model weights (current state values of control algorithm)

        :return: Tuple of current state vectors of contents (_ws, _ss, _hs, _ts, _ks), cache size (_b), and
        lagrange multiplier (_alpha)
        """

        return self._ws, self._ss, self._hs, self._ts, self._ks, self._b, self._alpha

    @override(Policy)
    def set_weights(self, weights: tuple):
        """Sets model weights (current state values of control algorithm)

        :param weights: Tuple of current state vectors of contents (_ws, _ss, _hs, _ts, _ks), cache size (_b), and
        Lagrange multiplier (_alpha)
        """

        self._ws = weights[0]
        self._ss = weights[1]
        self._hs = weights[2]
        self._ts = weights[3]
        self._ks = weights[4]
        self._b = weights[5]
        self._alpha = weights[6]

    @override(Policy)
    def export_model(self, export_dir: str):
        """Exports policy as HDF5 file to local directory for serving

        :param export_dir: Local writable directory
        """

        with h5py.File(export_dir, 'w') as f:
            f['/deghghan_cache_policy/ws'] = self._ws
            f['/deghghan_cache_policy/ss'] = self._ss
            f['/deghghan_cache_policy/hs'] = self._hs
            f['/deghghan_cache_policy/ts'] = self._ts
            f['/deghghan_cache_policy/ks'] = self._ks
            f['/deghghan_cache_policy/b'] = self._b
            f['/deghghan_cache_policy/alpha'] = self._alpha
            f['/deghghan_cache_policy'].attrs['checkpoint_json_indent'] = self._checkpoint_json_indent
            f['/deghghan_cache_policy'].attrs['is_reset'] = self._is_reset
            f['/deghghan_cache_policy'].attrs['alg_type'] = self._alg_type
            f['/deghghan_cache_policy'].attrs['n'] = self._n
            f['/deghghan_cache_policy'].attrs['beta'] = self._beta
            f['/deghghan_cache_policy'].attrs['c_type'] = self._c_type
            f['/deghghan_cache_policy'].attrs['c_coeff'] = self._c_coeff
            f['/deghghan_cache_policy'].attrs['lr_gamma'] = self._gamma

    @override(Policy)
    def export_checkpoint(self, export_dir: str):
        """Exports policy as JSON document to local directory for serving

        :param export_dir: Local writable directory
        """

        is_filtered = list(filter(lambda i: self._ts[i] > 0, range(0, self._n_content)))
        checkpoint = {'checkpoint_json_ident': str(self._checkpoint_json_indent),
                      'is_reset': str(self._is_reset),
                      'alg_type': self._alg_type,
                      'n': str(self._n),
                      'beta': str(self._beta),
                      'c_type': self._c_type,
                      'c_coeff': str(self._c_coeff),
                      'lr_gamma': str(self._gamma),
                      'is': [str(i) for i in is_filtered],
                      'ws': [str(self._ws[i]) for i in is_filtered],
                      'ss': [str(self._ss[i]) for i in is_filtered],
                      'hs': [str(self._hs[i]) for i in is_filtered],
                      'ts': [str(self._ts[i]) for i in is_filtered],
                      'ks': [str(self._ks[i]) for i in is_filtered],
                      'b': str(self._b),
                      'alpha': str(self._alpha)}
        with open(export_dir, 'w') as f:
            json.dump(checkpoint, f, indent=self._checkpoint_json_indent)

    @override(Policy)
    def import_model_from_h5(self, import_file: str):
        """Imports policy from local HDF5 file

        :param import_file: Local readable file
        """

        with h5py.File(import_file, 'r') as f:
            self._ws = f['/deghghan_cache_policy/ws']
            self._ss = f['/deghghan_cache_policy/ss']
            self._hs = f['/deghghan_cache_policy/hs']
            self._ts = f['/deghghan_cache_policy/ts']
            self._ks = f['/deghghan_cache_policy/ks']
            self._b = f['/deghghan_cache_policy/b']
            self._alpha = f['/deghghan_cache_policy/alpha']
            self._checkpoint_json_indent = f['/deghghan_cache_policy'].attrs['checkpoint_json_indent']
            self._is_reset = f['/deghghan_cache_policy'].attrs['is_reset']
            self._alg_type = f['/deghghan_cache_policy'].attrs['alg_type']
            self._n = f['/deghghan_cache_policy'].attrs['n']
            self._beta = f['/deghghan_cache_policy'].attrs['beta']
            self._c_type = f['/deghghan_cache_policy'].attrs['c_type']
            self._c_coeff = f['/deghghan_cache_policy'].attrs['c_coeff']
            self._gamma = f['/deghghan_cache_policy'].attrs['lr_gamma']

    def _learn_one_step_primal(self, i: int, r: float, **kwargs):
        """Controls TTL value of content i and cache size by obtaining the primal solution of Eq. (9) in the ref.

        :param i: Content ID
        :param r: Remaining TTL of content i in the cache when it is requested
        """

        s = self._ss[i]
        t = self._ts[i]
        k = self._ks[i]

        # Derivative of utility for content i (See the beginning of Section V of the ref.)
        u_prime = self._compute_u_prime(i)

        b_c = np.sum(self._ss * self._hs)

        # Derivative of cost for extra cache storage (See Section IV-B of the ref.)
        c_prime = self._compute_c_prime(b_c - self._b)

        # Gradient ascent control (See Section VII-B of the ref.)
        self._ts[i] = max(0., t + k * (u_prime - s * c_prime))

        self._hs[i] = self._compute_h(i, r)     # Hit probability of content i
        self._b = self._compute_b()     # Updates cache size by solving Eq. (10) in the ref.

    def _learn_one_step_dual(self, i: int, r: float, **kwargs):
        """Controls TTL value of content i by obtaining the dual solution of Eq. (3) in the ref.

        :param i: Content ID
        :param r: Remaining TTL of content i in the cache when it is requested
        """

        t = self._ts[i]
        b = self._b
        alpha = self._alpha     # Lagrange multiplier of the dual problem of Eq. (3) in the ref.
        gamma = self._gamma     # Update rate for Lagrange multiplier

        # Inverse of derivative of utility function (See Eq. (5) and Section V of the ref.)
        self._hs[i] = h = self._compute_u_prime_inverse(i, alpha)

        if self._is_reset:  # Update of t_{i} (See Eq. (15) in Section VII-A of the ref.)
            self._ts[i] = -(t - r) * math.log(1. - h)
        else:
            self._ts[i] = -(t - r) * (1. - 1. / max(1. - h, self._epsilon))
        b_c = np.sum(self._ss * self._hs)                   # B_{c} in Section VII-A of the ref.

        # Gradient ascent control of alpha (See Section VII-A of the ref.)
        self._alpha = max(0., alpha + gamma * (b_c - b))

    def _learn_one_step_primal_dual(self, i: int, r: float, hit: bool, **kwargs):
        """Controls TTL value of content i and cache size by obtaining the primal-dual solution of Eq. (3) or Eq. (9)
        in the ref.

        :param i: Content ID
        :param r: Remaining TTL of content i in the cache when it is requested
        :param hit: Whether the requested content i is hit or missed in cache
        """

        h = self._hs[i]
        t = self._ts[i]
        b = self._b             # Cache size
        alpha = self._alpha     # Lagrange multiplier of the dual problem of Eq. (3) in the ref.
        gamma = self._gamma     # Update rate for Lagrange multiplier
        lambda_ = self._estimate_lambda(i, r)
        if hit:     # Gradient ascent control for t_{i} (See Eq. (16) in the ref.)
            self._ts[i] = t = t - (1. - self._compute_u_prime_inverse(i, alpha)) * h * lambda_
        else:
            self._ts[i] = t = t + self._compute_u_prime_inverse(i, alpha) * (1. - h) * lambda_
        self._hs[i] = self._compute_h(i, r)         # Hit probability of content i
        b_c = np.sum(self._ss * self._hs)  # B_{c} in Section VII-A of the ref.

        # Gradient ascent control for alpha (See the beginning of Section VII-C in the ref.)
        self._alpha = alpha + gamma * (b_c - b)

        self._b = self._compute_b()     # Updates cache size by solving Eq. (10) in the ref.

    def _compute_h(self, i: int, r: float) -> float:
        """Computes hit probability of content i

        :param i: Content ID
        :param r: Remaining TTL of content i in the cache when it is requested
        :return: Hit probability
        """

        t = self._ts[i]
        lambda_ = self._estimate_lambda(i, r)  # Estimation of lambda_{i} (See Section VII-D in the ref.)
        if self._is_reset:
            h = 1. - math.exp(-lambda_ * t)     # Eq. (2) in the ref.
        else:
            h = 1. - 1. / (1. + lambda_ * t)    # Eq. (1) in the ref.
        return h

    def _compute_u_prime(self, i: int) -> float:
        """Computes derivative of utility function for given content i. The utility function is defined at the
        beginning of Section V in the ref.

        :param i: Content i
        :return: Derivative of utility function for given content i
        """

        w = self._ws[i]
        h = self._hs[i]
        beta = self._beta   # Fairness parameter of utility function (See the beginning of Section V in the ref.)
        if self._beta >= 0 and beta != 1:
            u_prime = w / max(h ** beta, self._epsilon)
        else:
            u_prime = w / max(h, self._epsilon)
        return u_prime

    def _compute_u_prime_inverse(self, i: int, alpha: float) -> float:
        """Computes inverse of derivative of utility function for given content i and Lagrange multiplier alpha.
        The utility function is defined at the beginning of Section V in the ref.

        :param i: Content ID
        :return: Inverse of derivative of utility function for content i
        """

        n = self._n
        w = self._ws[i]
        s = self._ss[i]
        b = self._b         # Cache size
        beta = self._beta   # Fairness parameter of utility function (See the beginning of Section V in the ref.)
        if beta == 0:   # See Section V-A in the ref.
            us_prime_inverse = np.zeros(self._n)
            is_ordered = sorted(range(1, self._n), key=lambda i_: self._ws[i_] / self._ss[i_], reverse=True)
            ss_ordered = list(map(lambda i_: self._ss[i_], is_ordered))
            sum_s = 0.
            for i__, s in zip(is_ordered, ss_ordered):
                if sum_s + s <= b:
                    us_prime_inverse[i__] = 1.
                    sum_s += s
                elif sum_s < b:
                    us_prime_inverse[i__] = (b - sum_s) / s
                else:
                    break
            u_prime_inverse = us_prime_inverse[i]
        elif beta == 1.:    # See Section V-B in the ref.
            u_prime_inverse = w / max(alpha * s, self._epsilon)
        elif beta == np.inf:    # See Section V-D in the ref.
            u_prime_inverse = b / (s * (n - 1))
        else:
            u_prime_inverse = w ** (1. / beta) / max((alpha * s) ** (1. / beta), self._epsilon)
        u_prime_inverse = min(1, u_prime_inverse)
        return u_prime_inverse

    def _compute_c_prime(self, x: float) -> float:
        """Computes derivative of cost for extra caching storage (See Section IV-B of the ref.). We defined four types
        of cost functions: Linear, square, cubic, and exponential

        :param x: Size of extra caching storage
        :return: Derivative of cost function for extra caching storage usage x
        """

        if self._c_type == 'square':
            c_prime = self._c_coeff * 2. * x
        elif self._c_type == 'cubic':
            c_prime = self._c_coeff * 3. * x ** 2.
        elif self._c_type == 'exponential' or self._c_type == 'exp':
            c_prime = self._c_coeff * math.exp(x)
        else:
            c_prime = self._c_coeff     # c_type == 'linear'
        return c_prime

    def _compute_b(self) -> float:
        """Computes elastic cache size by solving Eq. (10) in the reference. The Eq. (10) is solved by a fixed point
        iteration

        :return: Elastic cache size (fixed point solution B^{*} of Eq. (10) in the ref.)
        """

        def f(b_star: float) -> float:  # Eq. (10) in the ref.
            return sum([self._ss[i] *
                        self._compute_u_prime_inverse(i, self._ss[i] * self._compute_c_prime(b_star - self._b))
                        for i in range(1, self._n)])
        b_star_ = optimize.fixed_point(f, self._b)  # Solves b_star = f(b_star) through a fixed point iteration method
        return b_star_.item()

    def _estimate_lambda(self, i: int, r: float):
        """Estimates arrival rate of content i based on _ts[i] and r

        :param i: Content ID
        :param r: Remaining TTL value of the content i in the cache
        :return: Arrival rate of content i
        """

        # Avoids divide-by-zero error by adopting _epsilon as a minimum denominator
        return 1. / max(self._ts[i] - r, self._epsilon)

    def compute_u(self, i: int, h: float) -> float:
        """
        Compute utility function of content i for given hit probability h

        :param i: Content ID
        :param h: Hit probability
        :return: Utility value of content i for hit probability h
        """

        w = self._ws[i]
        beta = self._beta

        if beta == 1.:
            return w * math.log(max(h, self._epsilon))
        else:
            return w * h ** (1. - beta) / (1. - beta)

    def compute_c(self, x: float) -> float:
        """Computes cost for extra caching storage (See Section IV-B of the ref.). We defined four types of cost
        functions: Linear, square, cubic, and exponential

        :param x: Size of extra caching storage
        :return: Cost for extra caching storage usage x
        """

        if self._c_type == 'square':
            c = self._c_coeff * (x ** 2)
        elif self._c_type == 'cubic':
            c = self._c_coeff * (x ** 3)
        elif self._c_type == 'exponential' or self._c_type == 'exp':
            c = self._c_coeff * math.exp(x)
        else:
            c = self._c_coeff * x     # c_type == 'linear'
        return c
