# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

import sys
import os

# Add IcarusGym and project root to Python path
sys.path.insert(0, '/home/labry/git/IcarusGym')
sys.path.insert(0, '/home/labry/git/dehghan-cache')

import experiments.dummy_experiment.config_dummy as conf
import ray
import gymnasium as gym

from dehghan_cache.dummy_cache_agent import DummyCacheAgent
from icarusgym.envs import *
from ray.tune.registry import register_env


def env_creator(env_config):
    return gym.make(id='TtlCache-v0', config=env_config)


def main():
    print("Starting Dummy Cache Agent experiment...")
    
    env_config = {'config_path': f'/home/labry/git/dehghan-cache/experiments/dummy_experiment/{conf.TTLSIM_CONFIG_PATH}',
                  'output_path': conf.ICARUS_OUTPUT,
                  'ttl_max': conf.TTL_MAX,
                  'content_max': conf.CONTENT_MAX,
                  'cache_size_max': conf.CACHE_SIZE_MAX}
    
    print(f"Environment config: {env_config}")
    
    # Initialize Ray
    print("Initializing Ray...")
    ray.init()
    print("Ray initialized successfully")
    
    # Register environment
    print("Registering TtlCache environment...")
    register_env("TtlCache-v0", env_creator)
    print("Environment registered successfully")
    
    # Create algorithm config for RLlib 2.8.1+
    print("Creating DummyCache algorithm config...")
    config = DummyCacheAgent.get_default_config().copy()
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
        'c_type': conf.C_TYPE,
        'c_coeff': conf.C_COEFF,
        'w_preprocess_type': conf.W_PREPROCESS_TYPE,
        'epsilon': conf.EPSILON,
        'arrival_stats_type': conf.ARRIVAL_STATS_TYPE,
        'arrival_stats_config': {'estimate_type': conf.ARRIVAL_STATS_ESTIMATE_TYPE,
                                 'lr': conf.ARRIVAL_STATS_LR,
                                 'z': conf.ARRIVAL_STATS_Z},
        'env': 'TtlCache-v0',
        'env_config': env_config
    })
    print("Algorithm config updated successfully")
    
    # Create and train agent
    print("Creating DummyCacheAgent...")
    agent = DummyCacheAgent(config=config)
    print("Agent created successfully")
    
    print(f"Starting training for {conf.NUM_EPISODES} episodes...")
    for i in range(conf.NUM_EPISODES):
        print(f"Episode {i+1}/{conf.NUM_EPISODES} starting...")
        results = agent.train()
        print(f"Episode {i+1} completed: {results}")
    
    # Clean up
    print("Stopping agent...")
    agent.stop()
    print("Shutting down Ray...")
    ray.shutdown()
    print("Dummy Cache Agent experiment completed successfully!")


if __name__ == "__main__":
    main()
