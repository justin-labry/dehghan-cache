"""Dummy network caching agent that may be useful for performance monitoring-only purpose. For example, we may use this
dummy agent as a passive one that measures the performance of self-act caching environment such as LFU, LRU or FIFO
algorithm case. Of course, the self-act environment will ignore the random actions from dummy agent
"""

# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

import logging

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
    'callbacks': None,          # Callbacks class for logging custom performance metrics
    'callbacks_config': None,   # Configs for callbacks

    # Type of utility function: 'beta-fairness', 'fifo', and 'lru'. Default is 'beta-fairness'
    'utility_type': 'beta-fairness',

    'utility_config': {  # Configs for utility function object
        # Input value of utility function: 'hit-probability' and 'hit-rate'. Default is 'hit-probability'
        'input': 'hit-probability',

        # Fairness parameter of beta fairness utility function (See the beginning of Section V in the ref. 1)
        'beta': 1.
    },

    'n': 16,    # Number of contents
    'w_0': 1,   # Initial weight of each content
    's_0': 1,   # Initial size of each content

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
        # Type of estimation: 'total-average' and 'moving-average'. Effective only for 'inter-arrival-time' statistics
        # type
        'estimate_type': 'total-average',

        'lr': 0.01,     # Update rate for arrival estimate. Effective for 'moving-average' estimate type
        'z': 0.8        # Skewness parameter. Effective only for 'zipf' statistics type
    },
})


def validate_config(config: dict):
    config['rollout_fragment_length'] = 1
    config['min_iter_time_s'] = 1
    config['train_batch_size'] = 1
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
        logger.info('Utility function input is invalid. Setting default one: beta-fairness.')
        config['utility_config']['input'] = 'hit-probability'
    if config['c_type'] not in ['linear', 'square', 'cubic', 'exponential', 'exp']:
        logger.info('Cost function type is invalid. Setting default one: linear.')
        config['c_type'] = 'linear'
    if config['w_preprocess_type'] not in ['none', 'lambda-as-w', 'lambda-weighted']:
        logger.info('Weight preprocessing type is invalid. Setting default one: none.')
        config['w_preprocess_type'] = 'none'
    if config['arrival_stats_type'] not in ['inter-arrival-time', 'arrival-rate', 'zipf']:
        logger.info('Arrival statistics type is invalid. Setting default one: inter-arrival-time.')
        config['arrival_stats_type'] = 'inter-arrival-time'
    if config['arrival_stats_config']['estimate_type'] not in ['total-average', 'moving-average']:
        logger.info('Arrival statistics estimate type is invalid. Setting default one: total-average.')
        config['arrival_stats_config']['estimate_type'] = 'total-average'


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
