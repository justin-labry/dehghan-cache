"""Dummy network caching agent that may be useful for performance monitoring-only purpose. For example, we may use this
dummy agent as a passive one that measures the performance of self-act caching environment such as LFU, LRU or FIFO
algorithm case. Of course, the self-act environment will ignore the random actions from dummy agent
"""

# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

import logging

from dehghan_cache.evaluation.dehghan_cache_callbacks import DehghanCacheCallbacks
from dehghan_cache.dummy_cache_policy import DummyCachePolicy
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
    'callbacks': DehghanCacheCallbacks,     # Callbacks class for logging custom performance metrics
    'callbacks_config': {                   # Configs for callbacks object
        # Importance weight for cache cost in performance objective compared to utility
        'xi': 0.,

        'perf_measure_interval': 1.,
        'use_influxdb_log': False,          # Whether to log experimental results to InfluxDB
        'influxdb_log_config': {            # Configs for InfluxDB logging
            'host': 'localhost',
            'port': '8086',
            'username': 'default_user',
            'password': 'default_password',
            'database': 'dummy_simu_result',
            'agent_decision_interval': '2019/10/09-01:00:00',
            'virtual_simu_start_time': 1.
        }
    },

    # Type of utility function: 'beta-fairness', 'fifo', and 'lru'. Default is 'beta-fairness'
    'utility_type': 'beta-fairness',

    'utility_config': {         # Configs for utility function object

        # Fairness parameter of beta fairness utility function (See the beginning of Section V in the ref.)
        'beta': 1.
    },
    'n': 16,                    # Number of contents
    'w': 1,                     # Weight of each content
    's': 1,                     # Size of each content

    # Type of cost for extra storage: 'linear', 'cubic', 'square', and 'exponential' ('exp'). Default is 'linear'
    'c_type': 'linear',

    'c_coeff': 0.01,            # Coefficient of cost function for extra storage
    'is_lambda_as_w': True,     # Whether lambda as w
    'epsilon': 1e-9,            # Small instead-of-zero value used for avoiding divide-by-zero error

    # Update rate of lambda (content request rate). This is used only when config['is_lambda_as_w'] == True
    'lambda_update_rate': 0.1
})


def validate_config(config: dict):
    config['rollout_fragment_length'] = 1
    config['train_batch_size'] = 1
    config['utility_type'] = config['utility_type'].lower()
    config['c_type'] = config['c_type'].lower()
    if config['utility_type'] not in ['fifo', 'lru', 'beta-fairness']:
        logger.info('Utility function type is invalid. Setting default one: beta-fairness.')
        config['utility_type'] = 'beta-fairness'
    if config['c_type'] not in ['linear', 'square', 'cubic', 'exponential', 'exp']:
        logger.info('Cost function type is invalid. Setting default one: linear.')
        config['c_type'] = 'linear'


def execution_plan(workers: WorkerSet, config: dict):
    rollouts = ParallelRollouts(workers, mode="bulk_sync")
    train_op = rollouts.combine(ConcatBatches(min_batch_size=
                                              config['train_batch_size'])).for_each((TrainOneStep(workers)))
    return StandardMetricsReporting(train_op, workers, config)


DummyCacheAgent = build_trainer(
    name="DummyCache",
    default_policy=DummyCachePolicy,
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
