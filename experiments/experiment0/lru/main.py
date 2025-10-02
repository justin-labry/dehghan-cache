# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

import sys

# Add IcarusGym and project root to Python path
sys.path.insert(0, '/home/labry/git/IcarusGym')
sys.path.insert(0, '/home/labry/git/dehghan-cache')

import experiments.experiment0.lru.config_fig_5 as conf
import ray

from dehghan_cache.dummy_cache_agent import DummyCacheAgent
from icarusgym.envs import *
from ray.tune.registry import register_env


def env_creator(env_config):
    return gym.make(id='PassiveAgentCache-v0', config=env_config)

def main():
    env_config = {'config_path': f'/home/labry/git/dehghan-cache/experiments/experiment0/lru/{conf.TTLSIM_CONFIG_PATH}',
                  'output_path': conf.ICARUS_OUTPUT,
                  'content_max': conf.CONTENT_MAX}
    config = {'timesteps_per_iteration': conf.WORKLOAD_N_MEASURED,
              'callbacks': conf.CALLBACKS,
              'callbacks_config': {'episode_measurement_begin': conf.EPISODE_MEASUREMENT_BEGIN,
                                   'result_output_file_name': conf.RESULT_OUTPUT_FILE_NAME},
              'utility_type': conf.UTILITY_TYPE,
              'utility_config': {'input': conf.UTILITY_INPUT,
                                 'beta': conf.UTILITY_BETA},
              'n': conf.N,
              'w_0': conf.W_0,
              's_0': conf.S_0,
              'c_type': conf.C_TYPE,
              'c_coeff': conf.C_COEFF,
              'w_preprocess_type': conf.W_PREPROCESS_TYPE,
              'arrival_rate_estimate_type': conf.ARRIVAL_RATE_ESTIMATE_TYPE,
              'arrival_rate_estimate_config': {'lr': conf.LR_ARRIVAL_RATE},
              'env_config': env_config,
              'disable_env_checking': True,  # Disable environment checking
              'rollout_fragment_length': 1,  # Force single step rollouts
              'train_batch_size': 1,  # Force single step training
              'min_train_timesteps_per_iteration': 1,  # Force minimum training
              'min_sample_timesteps_per_iteration': 1,  # Force minimum sampling
              'exploration_config': {'type': 'Random'},  # Simple exploration
              'num_workers': 0,  # Use local worker only
              'framework': 'torch',  # Use torch framework
              'clip_actions': False,  # Don't clip actions
              'clip_rewards': False}  # Don't clip rewards
    ray.init()
    register_env("PassiveAgentCache-v0", env_creator)
    agent = DummyCacheAgent(config=config, env='PassiveAgentCache-v0')
    for i in range(conf.NUM_EPISODES):
        results = agent.train()
        print(results)
    agent.stop()


if __name__ == "__main__":
    main()
