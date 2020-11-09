"""
Dehghan's utility maximization-based network caching agent for controlling time-to-live (TTL) value of each contents
in a network cache. This is implemented based on following reference:
M. Dehghan et al., "A utility optimization approach to network cache design," IEEE/ACM Trans. Netw., vol. 27, no. 3,
pp. 1013-1027, May 2019 (Earlier version of the paper is presented in IEEE INFOCOM 2016).
"""

# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

import logging

from dehghan_cache.dehghan_cache_policy import DehghanCachePolicy
from ray.rllib.agents.trainer import with_common_config
from ray.rllib.agents.trainer_template import build_trainer
from ray.rllib.execution.rollout_ops import ParallelRollouts, ConcatBatches
from ray.rllib.execution.train_ops import TrainOneStep
from ray.rllib.execution.metric_ops import StandardMetricsReporting
from ray.rllib.evaluation.worker_set import WorkerSet


logger = logging.getLogger(__name__)


DEFAULT_CONFIG = with_common_config({
    'num_workers': 0,
    "rollout_fragment_length": 1,
    "train_batch_size": 1,
    'callbacks': None,              # Callbacks class for logging custom performance metrics
    'callbacks_config': None,       # Configs for callbacks
    "checkpoint_json_indent": 4,    # Number of indentation of JSON document for checkpoint
    'is_reset': False,              # Whether the cache policy is reset or non-reset

    # Type of gradient update algorithm: 'primal', 'dual', and 'primal-dual'. Default is 'primal-dual'
    'alg_type': 'primal-dual',

    # Type of utility function: 'beta-fairness', 'fifo', and 'lru'. Default is 'beta-fairness'
    'utility_type': 'beta-fairness',

    'utility_config': {                 # Configs for utility function object
        # Fairness parameter of beta fairness utility function (See the beginning of Section V in the ref.)
        'beta': 1.
    },
    'n': 16,                            # Number of contents
    'w': 1,                             # Weight of each content
    's': 1,                             # Size of each content
    'b_initial': 5,                     # Initial cache size
    't_default': 4.0,                   # Default time-to-live (TTL) value for unseen content

    # Type of cost for extra storage: 'linear', 'cubic', 'square', and 'exponential' ('exp'). Default is 'linear'
    'c_type': 'linear',

    'c_coeff': 0.01,                    # Coefficient of cost function for extra storage
    'lr_k': 0.001,                      # TTL update rate for each content
    'lr_gamma': 0.001,                  # Update rate for Lagrange multiplier (See Section VII in the ref.)
    'is_lambda_as_w': True,             # Whether lambda as w
    'epsilon': 1e-6,                    # Small instead-of-zero value used for avoiding divide-by-zero error

    # Whether cache size is elastic or not. True means 'elastic', and False means 'fixed'. If cache size is elastic,
    # agent control not only TTL values, but also cache size. If it is fixed, agent controls only TTL values
    'is_elastic_b': True,

    # Cache size update interval. 0 means that cache size is updated for each action. This setting is effective when
    # is_elastic_b parameter is True
    'b_update_interval': 0.,

    # Type of arrival rate (lambda) calculation: 'mu-estimate', 'lambda-estimate', and 'zipf'. 'mu-estimate' means that
    # lambda is indirectly estimated by estimating the average of inter-arrival time. 'lambda-estimate' means that
    # lambda is directly estimated by dividing the number of arrivals by time. 'zipf' means that lambda follows Zipf
    # distribution with 1 / i^{z} where i is content ID and z is skewness parameter. Default is 'mu-estimate'
    'lambda_calc_type': 'mu-estimate',
    'lambda_calc_config': {             # Configs for lambda calculation
        'z': 0.8                        # Skewness parameter. Effective only for 'zipf' calculation type
    },
})


def validate_config(config: dict):
    config['rollout_fragment_length'] = 1
    config['min_iter_time_s'] = 1
    config['train_batch_size'] = 1
    config['alg_type'] = config['alg_type'].lower()
    config['utility_type'] = config['utility_type'].lower()
    config['c_type'] = config['c_type'].lower()
    if config['alg_type'] not in ['primal', 'dual', 'primal-dual']:
        logger.info('Algorithm type is invalid. Setting default one: primal-dual.')
        config['alg_type'] = 'primal-dual'
    if config['utility_type'] not in ['fifo', 'lru', 'beta-fairness']:
        logger.info('Utility function type is invalid. Setting default one: beta-fairness.')
        config['utility_type'] = 'beta-fairness'
    if config['c_type'] not in ['linear', 'square', 'cubic', 'exponential', 'exp']:
        logger.info('Cost function type is invalid. Setting default one: linear.')
        config['c_type'] = 'linear'
    if config['utility_type'] == 'fifo' and config['is_reset']:
        logger.info('FIFO utility function should be used with non-reset TTL cache. Setting non-reset TTL mode.')
        config['is_reset'] = False
    if config['utility_type'] == 'lru' and not config['is_reset']:
        logger.info('LRU utility function should be used with reset TTL cache. Setting reset TTL mode.')
        config['is_reset'] = True
    if not config['alg_type'] == 'dual' and config['is_elastic_b']:
        logger.info('Cache size should be fixed when we use dual type gradient update. Setting fixed sized cache mode')
        config['is_elastic_b'] = False


def execution_plan(workers: WorkerSet, config: dict):
    rollouts = ParallelRollouts(workers, mode="bulk_sync")
    train_op = rollouts.combine(ConcatBatches(min_batch_size=
                                              config['train_batch_size'])).for_each((TrainOneStep(workers)))
    return StandardMetricsReporting(train_op, workers, config)


DehghanCacheAgent = build_trainer(
    name="DehghanCache",
    default_policy=DehghanCachePolicy,
    default_config=DEFAULT_CONFIG,
    validate_config=validate_config,
    get_initial_state=None,
    get_policy_class=None,
    before_init=None,
    make_workers=None,
    make_policy_optimizer=None,
    after_init=None,
    before_train_step=None,
    after_optimizer_step=None,
    after_train_result=None,
    collect_metrics_fn=None,
    before_evaluate_fn=None,
    mixins=[],
    execution_plan=execution_plan)
