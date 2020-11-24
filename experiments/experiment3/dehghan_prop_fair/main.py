import experiments.experiment3.dehghan_prop_fair.config as conf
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
              # 'callbacks_config': Experiment3Callbacks.DEFAULT_CONFIG,
              'callbacks_config': {'xi': 0.,
                                   'perf_measure_interval': conf.PERF_MEASURE_INTERVAL,
                                   'algorithm': conf.ALGO_NAME,
                                   'use_influxdb_log': False,
                                   'influxdb_log_config': {'host': conf.INFLUXDB_HOST,
                                                           'port': conf.INFLUXDB_PORT,
                                                           'username': conf.INFLUXDB_USERNAME,
                                                           'password': conf.INFLUXDB_PASSWORD,
                                                           'database': conf.INFLUXDB_DATABASE,
                                                           'virtual_simu_start_time': conf.INFLUXDB_V_SIMU_START_TIME}},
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
