import experiments.test_lfu_dehghan.config as conf
import ray

from dehghan_cache.dehghan_cache_agent import DehghanCacheAgent
from icarusgym.envs import *
from ray.tune.registry import register_env


def env_creator(env_config):
    return gym.make(id='CachingDehghan-v0', config=env_config)


def main():
    n_train = 1
    env_config = {'ttlsim_config_path': conf.TTLSIM_CONFIG_PATH,
                  'output': conf.ICARUS_OUTPUT,
                  'ttl_max': conf.TTL_MAX,
                  'content_max': conf.N,
                  'cache_size_max': conf.CACHE_SIZE_MAX}
    config = {'timesteps_per_iteration': conf.EPISODES_PER_ITER * conf.WORKLOAD_N_MEASURED,
              'callbacks': conf.CALLBACKS,
              'perf_test_callbacks_config': {'hit_prob_update_rate': conf.HIT_PROB_UPDATE_RATE,
                                             'result_output_file_name': conf.RESULT_OUTPUT_FILE_NAME},
              'is_reset': conf.IS_RESET,
              'alg_type': conf.ALG_TYPE,
              'utility_type': conf.UTILITY_TYPE,
              'utility_config': {'beta': conf.UTILITY_BETA},
              'n': conf.N,
              'b_initial': conf.CACHE_SIZE_MIN,
              't_default': conf.T_DEFAULT,
              'c_type': conf.C_TYPE,
              'c_coeff': conf.C_COEFF,
              'lr_k': conf.LR_K,
              'lr_gamma': conf.LR_GAMMA,
              'is_lambda_as_w': conf.IS_LABMDA_AS_W,
              'is_elastic_b': conf.IS_ELASTIC_B,
              'b_update_interval': conf.B_UPDATE_INTERVAL,
              'env_config': env_config}
    ray.init()
    register_env('CachingDehghan-v0', env_creator)
    agent = DehghanCacheAgent(config=config, env='CachingDehghan-v0')
    for i in range(n_train):
        results = agent.train()
        print(results)
    agent.stop()


if __name__ == "__main__":
    main()
