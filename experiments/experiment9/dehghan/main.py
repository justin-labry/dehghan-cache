# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

import experiments.experiment9.dehghan.config_gns_beta0_s1 as conf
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
                  'content_max': conf.CONTENT_MAX,
                  'cache_size_max': conf.CACHE_SIZE_MAX}
    config = {'timesteps_per_iteration': conf.WORKLOAD_N_MEASURED,
              'callbacks': conf.CALLBACKS,
              'callbacks_config': {'xi': conf.XI,
                                   'perf_measure_interval': conf.PERF_MEASURE_INTERVAL,
                                   'epsilon': conf.CALLBACKS_EPSILON,
                                   'use_influxdb_log': conf.USE_INFLUXDB_LOG,
                                   'influxdb_log_config':
                                       {'host': conf.INFLUXDB_HOST,
                                        'port': conf.INFLUXDB_PORT,
                                        'username': conf.INFLUXDB_USERNAME,
                                        'password': conf.INFLUXDB_PWD,
                                        'database': conf.INFLUXDB_DB,
                                        'virtual_simu_start_time': conf.INFLUXDB_VIRTUAL_SIMU_START_TIME},
                                   'algorithm': conf.ALG_NAME,
                                   'result_output_file_name': conf.RESULT_OUTPUT_FILE_NAME,
                                   'ws_groups': None,
                                   'optimal_objectives': conf.OPTIMAL_OBJECTIVES,
                                   'baseline_objectives': conf.BASELINE_OBJECTIVES,
                                   'acc_stats_renewal_times': conf.ACC_STATS_RENEWAL_TIMES,
                                   'moving_avg_obj_rate': conf.MOVING_AVG_OBJ_RATE},
              'is_reset': conf.IS_RESET,
              'alg_type': conf.ALG_TYPE,
              'utility_type': conf.UTILITY_TYPE,
              'utility_config': {'input': conf.UTILITY_INPUT,
                                 'beta': conf.UTILITY_BETA,
                                 'w_norm': conf.UTILITY_W_NORM},
              'n': conf.N,
              'w_0': conf.W_0,
              's_0': conf.S_0,
              'b_0': conf.B_0,
              't_0': conf.T_0,
              'c_type': conf.C_TYPE,
              'c_coeff': conf.C_COEFF,
              'lr_k': conf.LR_K,
              'lr_gamma': conf.LR_GAMMA,
              'w_preprocess_type': conf.W_PREPROCESS_TYPE,
              'epsilon': conf.EPSILON,
              'is_elastic_b': conf.IS_ELASTIC_B,
              'b_update_interval': conf.B_UPDATE_INTERVAL,
              'arrival_stats_type': conf.ARRIVAL_STATS_TYPE,
              'arrival_stats_config': {'estimate_type': conf.ARRIVAL_STATS_ESTIMATE_TYPE,
                                       'lr': conf.ARRIVAL_STATS_LR,
                                       'z': conf.ARRIVAL_STATS_Z},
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
