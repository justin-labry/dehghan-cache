import experiments.experiment1.dehghan_max_min_fair.config_fig_5_mu as conf
import ray

from dehghan_cache.dehghan_cache_agent import DehghanCacheAgent
from icarusgym.envs import *
from ray.tune.registry import register_env


def env_creator(env_config):
    return gym.make(id='CachingDehghan-v0', config=env_config)


def main():
    env_config = {'ttlsim_config_path': conf.TTLSIM_CONFIG_PATH,
                  'output': conf.ICARUS_OUTPUT,
                  'ttl_max': conf.TTL_MAX,
                  'content_max': conf.N,
                  'cache_size_max': conf.N * conf.CACHE_RATIO}
    config = {'timesteps_per_iteration': conf.WORKLOAD_N_MEASURED,
              'callbacks': conf.CALLBACKS,
              # 'callbacks_config': Experiment1Callbacks.DEFAULT_CONFIG,
              'callbacks_config': {'episode_measurement_begin': conf.EPISODE_MEASUREMENT_BEGIN,
                                   'result_output_file_name': conf.RESULT_OUTPUT_FILE_NAME},
              'is_reset': conf.IS_RESET,
              'alg_type': conf.ALG_TYPE,
              'utility_type': conf.UTILITY_TYPE,
              'utility_config': {'beta': conf.UTILITY_BETA},
              'n': conf.N,
              'b_initial': conf.N * conf.CACHE_RATIO,
              't_default': conf.T_DEFAULT,
              'c_type': conf.C_TYPE,
              'c_coeff': conf.C_COEFF,
              'lr_k': conf.LR_K,
              'lr_gamma': conf.LR_GAMMA,
              'is_lambda_as_w': conf.IS_LABMDA_AS_W,
              'is_elastic_b': conf.IS_ELASTIC_B,
              'b_update_interval': conf.B_UPDATE_INTERVAL,
              'lambda_calc_type': conf.LAMBDA_CALC_TYPE,
              'lambda_calc_config': {'z': conf.Z},
              'env_config': env_config}
    ray.init()
    register_env("CachingDehghan-v0", env_creator)
    agent = DehghanCacheAgent(config=config, env='CachingDehghan-v0')
    for i in range(conf.NUM_EPISODES):
        results = agent.train()
        print(results)
    agent.stop()


if __name__ == "__main__":
    main()
