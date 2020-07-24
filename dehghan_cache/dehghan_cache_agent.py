from ray.rllib.agents.trainer import with_common_config
from ray.rllib.agents.trainer_template import build_trainer
from ray.rllib.execution.rollout_ops import ParallelRollouts, ConcatBatches
from ray.rllib.execution.train_ops import TrainOneStep
from ray.rllib.execution.metric_ops import StandardMetricsReporting


from dehghan_cache.dehghan_cache_policy import DehghanCachePolicy


DEFAULT_CONFIG = with_common_config({
    "rollout_fragment_length": 1,
    "min_iter_time_s": 1,
    "train_batch_size": 1,
    "checkpoint_json_indent": 4,
    'n_content': 8,
    'alg_type': 'primal-dual',
    'is_reset': False
})


def validate_config(config):
    config['rollout_fragment_length'] = 1
    config['min_iter_time_s'] = 1
    config['train_batch_size'] = 1


def execution_plan(workers, config):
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
