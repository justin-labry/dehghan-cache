"""
Dehghan's utility maximization-based network caching agent for controlling time-to-live (TTL) value of each contents
in a network cache. This is implemented based on following reference:
M. Dehghan et al., "A utility optimization approach to network cache design," IEEE/ACM Trans. Netw., vol. 27, no. 3,
pp. 1013-1027, May 2019 (Earlier version of the paper is presented in IEEE INFOCOM 2016).
"""

# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

import logging

from dehghan_cache.dehghan_cache_policy import DehghanCachePolicy
from dehghan_cache.evaluation.dehghan_cache_callbacks import DehghanCacheCallbacks
from ray.rllib.agents.trainer import with_common_config
from ray.rllib.agents.trainer_template import build_trainer
from ray.rllib.execution.rollout_ops import ParallelRollouts, ConcatBatches
from ray.rllib.execution.train_ops import TrainOneStep
from ray.rllib.execution.metric_ops import StandardMetricsReporting
from ray.rllib.evaluation.worker_set import WorkerSet


logger = logging.getLogger(__name__)


DEFAULT_CONFIG = with_common_config({
    "rollout_fragment_length": 1,
    "min_iter_time_s": 1,
    "train_batch_size": 1,
    'callbacks': DehghanCacheCallbacks,     # Callbacks class for logging custom performance metrics
    'callbacks_config': {                   # Configs for callbacks object
        'xi': 5.,
        'record_interval': 1.,
        'use_influxdb_log': False,          # Whether to log experimental results to InfluxDB
        'influxdb_log_config': {            # Configs for InfluxDB logging
            'host': 'localhost',
            'port': '8086',
            'username': 'default_user',
            'password': 'default_password',
            'database': 'dehghan_simu_result',
            'agent_decision_interval': '2019/10/09-01:00:00',
            'virtual_simu_start_time': 1.
        }
    },
    "checkpoint_json_indent": 4,            # Number of indentation of JSON document for checkpoint
    'is_reset': False,                      # Whether the cache policy is reset or non-reset

    # Type of gradient update algorithm: 'primal', 'dual', and 'primal-dual'. Default is 'primal-dual'
    'alg_type': 'primal-dual',

    # Type of utility function: 'beta-fairness', 'fifo', and 'lru'. Default is 'beta-fairness'
    'utility_type': 'beta-fairness',

    'utility_config': {         # Configs for utility function object

        # Fairness parameter of beta fairness utility function (See the beginning of Section V in the ref.)
        'beta': 1.
    },
    'n': 16,                    # Number of contents
    'w': 1,                     # Weight of each content
    's': 1,                     # Size of each content
    'b_initial': 5,             # Initial cache size
    't_default': 4.0,           # Default time-to-live (TTL) value for unseen content

    # Type of cost for extra storage: 'linear', 'cubic', 'square', and 'exponential' ('exp'). Default is 'linear'
    'c_type': 'linear',

    'c_coeff': 0.01,            # Coefficient of cost function for extra storage
    'lr_k': 0.001,              # TTL update rate for each content
    'lr_gamma': 0.001,          # Update rate for Lagrange multiplier (See Section VII in the ref.)
    'is_lambda_as_w': True,     # Whether lambda as w
    'epsilon': 1e-9             # Small instead-of-zero value used for avoiding divide-by-zero error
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
