"""
Dehghan's utility maximization-based network caching agent for controlling time-to-live (TTL) value of each contents
in a network cache. This policy also supports Panigrahy's hit rate based cache utility maximization. It is implemented
based on following references:
1. M. Dehghan et al., "A utility optimization approach to network cache design," IEEE/ACM Trans. Netw., vol. 27, no. 3,
pp. 1013-1027, May 2019 (Earlier version of the paper is presented in IEEE INFOCOM 2016).
2. N. K. Panigrahy et al., "Hit rate vs. hit probability based cache utility maximization," ACM SIGMETRICS Performance
Evaluation Review, vol. 45, no. 2, pp. 21-23, Sept. 2017.
"""

# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

import logging

from dehghan_cache.dehghan_cache_policy import DehghanCachePolicy
from ray.rllib.algorithms.algorithm import Algorithm
from ray.rllib.algorithms.algorithm_config import AlgorithmConfig
from ray.rllib.utils.annotations import override


logger = logging.getLogger(__name__)


# Default configuration for DehghanCache
DEFAULT_CONFIG = {
    'num_workers': 0,
    "rollout_fragment_length": 1,
    'train_batch_size': 1,
    'framework': 'torch',
    'clip_actions': False,
    'clip_rewards': False,
    'callbacks': None,              # Callbacks class for logging custom performance metrics
    'callbacks_config': None,       # Configs for callbacks
    "checkpoint_json_indent": 4,    # Number of indentation of JSON document for checkpoint
    'is_reset': False,              # Whether the cache policy is reset or non-reset

    # Type of gradient update algorithm: 'primal', 'dual', and 'primal-dual'. Default is 'primal-dual'
    'alg_type': 'primal-dual',

    # Type of utility function: 'beta-fairness', 'fifo', and 'lru'. Default is 'beta-fairness'
    'utility_type': 'beta-fairness',

    'utility_config': {             # Configs for utility function object
        # Input value of utility function: 'hit-probability' and 'hit-rate'. Default is 'hit-probability'
        'input': 'hit-probability',

        # Fairness parameter of beta fairness utility function (See the beginning of Section V in the ref. 1)
        'beta': 1.,

        # Value for normalizing weights when calculating the inverse of derivative of utility function. A proper weight
        # normalization improves the convergence speed of online stochastic gradient control. If this value is set as
        # 10, the weights are normalized so that the sum of weights becomes 10 in calculating the inverse of derivative
        # of utility function. 0 means 'no-normalization'.
        'w_norm': 0.
    },

    'n': 16,        # Number of contents
    'w_0': 1,       # Initial weight of each content
    's_0': 1,       # Initial size of each content
    'b_0': 5,       # Initial cache size
    't_0': 4.0,     # Initial time-to-live (TTL) value for unseen content

    # Type of cost for extra storage: 'linear', 'cubic', 'square', and 'exponential' ('exp'). Default is 'linear'
    'c_type': 'linear',

    'c_coeff': 0.01,    # Coefficient of cost function for extra storage
    'lr_k': 0.001,      # TTL update rate for each content
    'lr_gamma': 0.001,  # Update rate for Lagrange multiplier (See Section VII in the ref. 1)

    # Type of weight preprocessing: 'none', 'lambda-as-w', and 'lambda-weighted'. 'none' means that weight is used as it
    # is received from environment. 'lambda-as-w' means that arrival rate is used as weight instead of the one received
    # from environment. 'lambda-weighted' means that weight is re-weighted by arrival rate. In short, w = lambda * w.
    # Default is 'none'
    'w_preprocess_type': 'none',

    'epsilon': 1e-6,    # Small instead-of-zero value used for avoiding divide-by-zero error

    # Whether cache size is elastic or not. True means 'elastic', and False means 'fixed'. If cache size is elastic,
    # agent control not only TTL values, but also cache size. If it is fixed, agent controls only TTL values
    'is_elastic_b': False,

    # Cache size update interval. 0 means that cache size is updated for each action. This setting is effective when
    # is_elastic_b parameter is True
    'b_update_interval': 0.,

    # Type of arrival (lambda) statistics: 'inter-arrival-time', 'arrival-rate', and 'zipf'. 'inter-arrival-time' means
    # that lambda is indirectly estimated by estimating the average of inter-arrival time. 'arrival-rate' means that
    # lambda is directly estimated by dividing the number of arrivals by time. 'zipf' means that lambda follows Zipf
    # distribution with 1 / i^{z} where i is content ID and z is skewness parameter. Default is 'inter-arrival-time'
    'arrival_stats_type': 'inter-arrival-time',

    'arrival_stats_config': {   # Configs for arrival statistics
        # Type of estimation: 'total-average', 'moving-average', and 'unbiased-sampling'. 'unbiased-sampling' means that
        # inter-arrival time is estimated by unbiased sampling of remaining TTL in cache as described in Section VII-D
        # in ref. Note that this parameter is effective only for 'inter-arrival-time' statistics type
        'estimate_type': 'total-average',

        'lr': 0.01,     # Update rate for arrival estimate. Effective for 'moving-average' estimate type
        'z': 0.8        # Skewness parameter. Effective only for 'zipf' statistics type
    },

    # Size of brute-force searching for computing elastic cache size. Effective for when 'is_elastic_b' key is True
    'brute_margin': 10
}


def validate_config(config: dict):
    """Validate the configuration."""
    config['rollout_fragment_length'] = 1
    config['min_iter_time_s'] = 1
    config['train_batch_size'] = 1
    config['framework'] = 'torch'
    config['clip_actions'] = False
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


class DehghanCacheAlgorithm(Algorithm):
    """DehghanCache algorithm implementation for RLlib 2.8.1+."""
    
    @classmethod
    def get_default_config(cls) -> AlgorithmConfig:
        print(f"dehghan_cache_agent.py: DehghanCacheAlgorithm.get_default_config()")
        # Create config for RLlib 2.8.1+ - return the default config dict
        config = DEFAULT_CONFIG.copy()
        # Set the default policy class - use PolicySpec format for RLLib 2.8.1+
        from ray.rllib.policy.policy import PolicySpec
        config['policies'] = {'default_policy': PolicySpec(policy_class=DehghanCachePolicy)}
        config['policy_mapping_fn'] = lambda agent_id, episode, worker, **kwargs: 'default_policy'
        return config
    
    @override(Algorithm)
    def setup(self, config):
        """Setup the algorithm."""
        super().setup(config)
    
    @override(Algorithm)
    def training_step(self):
        print(f"dehghan_cache_agent.py: DehghanCacheAlgorithm.training_step()")
        """Perform one training step."""
        # Get sample batch from local worker
        local_worker = self.workers.local_worker()
        sample_batch = local_worker.sample()
        
        # Train on the collected sample
        train_results = {}
        if sample_batch is not None:
            # Get the policy
            policy = self.get_policy("default_policy")
            
            # Learn on the batch
            policy.learn_on_batch(sample_batch)
        
        return train_results


# For backward compatibility
DehghanCacheAgent = DehghanCacheAlgorithm
