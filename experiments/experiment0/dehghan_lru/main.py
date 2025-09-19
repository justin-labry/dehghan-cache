# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

import sys
import os

# Add IcarusGym and project root to Python path
sys.path.insert(0, '/home/labry/git/IcarusGym')
sys.path.insert(0, '/home/labry/git/dehghan-cache')

import experiments.experiment0.dehghan_lru.config_fig_5_mu as conf
import ray
import gymnasium as gym

from dehghan_cache.dehghan_cache_agent import DehghanCacheAgent
from icarusgym.envs import *
from ray.tune.registry import register_env


def env_creator(env_config):
    return gym.make(id='TtlCache-v0', config=env_config)


def main():
    env_config = {'config_path': f'/home/labry/git/dehghan-cache/experiments/experiment0/dehghan_lru/{conf.TTLSIM_CONFIG_PATH}',
                  'output_path': conf.ICARUS_OUTPUT,
                  'ttl_max': conf.TTL_MAX,
                  'content_max': conf.CONTENT_MAX,
                  'cache_size_max': conf.CACHE_SIZE_MAX}
    
    # Initialize Ray with faster shutdown
    ray.init(ignore_reinit_error=True, log_to_driver=False)
    
    # Register environment
    register_env("TtlCache-v0", env_creator)
    
    # Create algorithm config for RLlib 2.8.1+
    config = DehghanCacheAgent.get_default_config().copy()
    config.update({
        'timesteps_per_iteration': conf.TIMESTEPS_PER_ITERATION,
        'callbacks': conf.CALLBACKS,
        'callbacks_config': {'episode_measurement_begin': conf.EPISODE_MEASUREMENT_BEGIN,
                             'result_output_file_name': conf.RESULT_OUTPUT_FILE_NAME},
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
        'env': 'TtlCache-v0',
        'env_config': env_config,
        'disable_env_checking': True  # Disable environment checking to avoid initialization issues
    })
    
    # Create and train agent
    agent = DehghanCacheAgent(config=config)
    
    try:
        for i in range(conf.NUM_EPISODES):
            results = agent.train()
            print(f"Episode {i+1}: {results}")
    except KeyboardInterrupt:
        print("Training interrupted by user")
    except Exception as e:
        print(f"Training error: {e}")
    finally:
        # Clean up
        print("Cleaning up...")
        try:
            agent.stop()
        except Exception as e:
            print(f"Error stopping agent: {e}")
        
        try:
            ray.shutdown()
        except Exception as e:
            print(f"Error shutting down Ray: {e}")
        
        print("Cleanup completed. Exiting...")
        import sys
        sys.exit(0)


if __name__ == "__main__":
    main()
