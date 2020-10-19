import experiments.experiment_0_lfu.config as conf
import ray

from dehghan_cache.dummy_cache_agent import DummyCacheAgent
from icarusgym.envs import *
from ray.tune.registry import register_env


def env_creator(env_config):
    return gym.make(id='CachingSelf-v0', config=env_config)


def main():
    n_train = 1
    env_config = {'ttlsim_config_path': conf.TTLSIM_CONFIG_PATH,
                  'output': conf.ICARUS_OUTPUT,
                  'content_max': conf.CONTENT_MAX}
    config = {'timesteps_per_iteration': conf.EPISODES_PER_ITER * conf.WORKLOAD_N_MEASURED,
              'callbacks': conf.CALLBACKS,
              'main_experiment_callbacks_config': {'xi': conf.XI,
                                                   'perf_measure_interval': conf.PERF_MEASURE_INTERVAL,
                                                   'use_influxdb_log': conf.USE_INFLUXDB_LOG},
              'utility_type': conf.UTILITY_TYPE,
              'utility_config': {'beta': conf.UTILITY_BETA},
              'n': conf.CONTENT_MAX,
              'c_type': conf.C_TYPE,
              'c_coeff': conf.C_COEFF,
              'is_lambda_as_w': conf.IS_LABMDA_AS_W,
              'lambda_update_rate': conf.LAMBDA_UPDATE_RATE,
              'env_config': env_config}
    ray.init()
    register_env("CachingSelf-v0", env_creator)
    agent = DummyCacheAgent(config=config, env='CachingSelf-v0')
    for i in range(n_train):
        results = agent.train()
        print(results)
    agent.stop()


if __name__ == "__main__":
    main()
