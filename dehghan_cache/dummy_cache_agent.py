"""Dummy network caching agent that may be useful for performance monitoring-only purpose. For example, we may use this
dummy agent as a passive one that measures the performance of self-act caching environment such as LFU, LRU or FIFO
algorithm case. Of course, the self-act environment will ignore the random actions from dummy agent
"""

# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

import logging

from dehghan_cache.dummy_cache_policy import DummyCachePolicy
from ray.rllib.algorithms.algorithm import Algorithm
from ray.rllib.algorithms.algorithm_config import AlgorithmConfig
from ray.rllib.utils.annotations import override


logger = logging.getLogger(__name__)


# Default configuration for DummyCache
DEFAULT_CONFIG = {
    'num_workers': 0,
    "rollout_fragment_length": 1,
    'train_batch_size': 1,
    'framework': 'torch',
    'clip_actions': False,
    'clip_rewards': False,          # Disable reward clipping
    'callbacks': None,              # Callbacks class for logging custom performance metrics
    'callbacks_config': None,       # Configs for callbacks
    "checkpoint_json_indent": 4,    # Number of indentation of JSON document for checkpoint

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

    # Type of cost for extra storage: 'linear', 'cubic', 'square', and 'exponential' ('exp'). Default is 'linear'
    'c_type': 'linear',

    'c_coeff': 0.01,    # Coefficient of cost function for extra storage

    # Type of weight preprocessing: 'none', 'lambda-as-w', and 'lambda-weighted'. 'none' means that weight is used as it
    # is received from environment. 'lambda-as-w' means that arrival rate is used as weight instead of the one received
    # from environment. 'lambda-weighted' means that weight is re-weighted by arrival rate. In short, w = lambda * w.
    # Default is 'none'
    'w_preprocess_type': 'none',

    'epsilon': 1e-6,    # Small instead-of-zero value used for avoiding divide-by-zero error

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
    }
}


def validate_config(config: dict):
    """Validate the configuration."""
    config['rollout_fragment_length'] = 1
    config['min_iter_time_s'] = 1
    config['train_batch_size'] = 1
    config['framework'] = 'torch'
    config['clip_actions'] = False
    config['utility_type'] = config['utility_type'].lower()
    config['utility_config']['input'] = config['utility_config']['input'].lower()
    config['c_type'] = config['c_type'].lower()
    config['w_preprocess_type'] = config['w_preprocess_type'].lower()
    config['arrival_stats_type'] = config['arrival_stats_type'].lower()
    config['arrival_stats_config']['estimate_type'] = config['arrival_stats_config']['estimate_type'].lower()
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


class DummyCacheAlgorithmConfig(AlgorithmConfig):
    """Custom config for DummyCache algorithm to override is_atari property."""
    
    @property
    def is_atari(self):
        """Override is_atari to prevent environment creation during config check."""
        return False


class DummyCacheAlgorithm(Algorithm):
    """DummyCache algorithm implementation for RLlib 2.8.1+."""
    
    @classmethod
    def get_default_config(cls) -> AlgorithmConfig:
        # Create config for RLlib 2.8.1+ - return the default config dict
        config = DEFAULT_CONFIG.copy()
        # Set the default policy
        config['policies'] = {"default_policy": (DummyCachePolicy, None, None, None)}
        config['policy_mapping_fn'] = lambda agent_id, episode, worker, **kwargs: "default_policy"
        # Disable environment checking to avoid config issues
        config['disable_env_checking'] = True
        # Don't set env here to avoid is_atari check
        return config
    
    @override(Algorithm)
    def setup(self, config):
        """Setup the algorithm."""
        # Policies are already set in get_default_config, no need to set them here
        super().setup(config)
    
    @property
    def is_atari(self):
        """Override is_atari to prevent environment creation during config check."""
        return False
    
    @override(Algorithm)
    def training_step(self):
        """Perform one training step."""
        logger.info('training_step started')
        # Get sample batches from workers
        sample_batches = []
        for worker in [self.workers.local_worker()]:
            logger.info('calling worker.sample()')
            sample_batch = worker.sample()
            logger.info('worker.sample() returned')
            if sample_batch is not None:
                sample_batches.append(sample_batch)
        
        logger.info('collected %d sample batches', len(sample_batches))
        # Train on the collected samples
        train_results = {}
        for sample_batch in sample_batches:
            # Get the policy
            policy = self.get_policy("default_policy")
            
            # Extract the policy's batch from MultiAgentBatch
            if hasattr(sample_batch, 'policy_batches'):
                # MultiAgentBatch - extract the batch for our policy
                if "default_policy" in sample_batch.policy_batches:
                    policy_batch = sample_batch.policy_batches["default_policy"]
                else:
                    logger.warning(f'default_policy not found in policy_batches. Keys: {list(sample_batch.policy_batches.keys())}')
                    continue
            else:
                # Already a single policy batch
                policy_batch = sample_batch
            
            # Learn on the batch
            policy.learn_on_batch(policy_batch)
        
        logger.info('training_step completed')
        return train_results


# For backward compatibility
DummyCacheAgent = DummyCacheAlgorithm
