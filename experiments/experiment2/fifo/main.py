import experiments.experiment2.fifo.config_alpha_1_2 as conf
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
                  'content_max': conf.N}
    config = {'timesteps_per_iteration': conf.WORKLOAD_N_MEASURED,
              'callbacks': conf.CALLBACKS,
              # 'callbacks_config': Experiment1Callbacks.DEFAULT_CONFIG,
              'callbacks_config': {'episode_measurement_begin': conf.EPISODE_MEASUREMENT_BEGIN,
                                   'result_output_file_name': conf.RESULT_OUTPUT_FILE_NAME},
              'utility_type': conf.UTILITY_TYPE,
              'utility_config': {'beta': conf.UTILITY_BETA},
              'n': conf.N,
              'c_type': conf.C_TYPE,
              'c_coeff': conf.C_COEFF,
              'is_lambda_as_w': conf.IS_LABMDA_AS_W,
              'env_config': env_config}
    ray.init()
    register_env("CachingSelf-v0", env_creator)
    agent = DummyCacheAgent(config=config, env='CachingSelf-v0')
    for i in range(conf.NUM_EPISODES):
        results = agent.train()
        print(results)
    agent.stop()


if __name__ == "__main__":
    main()
