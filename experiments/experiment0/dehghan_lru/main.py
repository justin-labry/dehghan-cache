# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>
# Modified by Gemini to control training by the number of episodes.

import sys
import os
import time

# Add IcarusGym and project root to Python path
# Please adjust these paths if your project structure is different.
sys.path.insert(0, '/home/labry/git/IcarusGym')
sys.path.insert(0, '/home/labry/git/dehghan-cache')

import experiments.experiment0.dehghan_lru.config_fig_5_mu as conf
import ray
import gymnasium as gym

from dehghan_cache.dehghan_cache_agent import DehghanCacheAgent
from icarusgym.envs import *
from ray.tune.registry import register_env


def env_creator(env_config):
    """Custom environment creator function for Ray."""
    return gym.make(id='TtlCache-v0', config=env_config)


def main():
    """Main function to set up and run the training."""
    env_config = {
        'config_path': f'/home/labry/git/dehghan-cache/experiments/experiment0/dehghan_lru/{conf.TTLSIM_CONFIG_PATH}',
        'output_path': conf.ICARUS_OUTPUT,
        'ttl_max': conf.TTL_MAX,
        'content_max': conf.CONTENT_MAX,
        'cache_size_max': conf.CACHE_SIZE_MAX
    }

    # Initialize Ray
    ray.init(ignore_reinit_error=True, log_to_driver=False)

    # Register the custom environment
    register_env("TtlCache-v0", env_creator)

    # --- Configuration Changes ---
    # The original configuration forced single-step execution, which is inefficient
    # and not the intended use of RLlib. These settings have been removed to allow
    # RLlib to properly batch data for faster and more stable training.
    # The training loop will now be controlled by monitoring the total episodes completed.
    config = DehghanCacheAgent.get_default_config().copy()
    config.update({
        'callbacks': conf.CALLBACKS,
        'callbacks_config': {
            'episode_measurement_begin': conf.EPISODE_MEASUREMENT_BEGIN,
            'result_output_file_name': conf.RESULT_OUTPUT_FILE_NAME
        },
        'is_reset': conf.IS_RESET,
        'alg_type': conf.ALG_TYPE,
        'utility_type': conf.UTILITY_TYPE,
        'utility_config': {
            'input': conf.UTILITY_INPUT,
            'beta': conf.UTILITY_BETA,
            'w_norm': conf.UTILITY_W_NORM
        },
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
        'arrival_stats_config': {
            'estimate_type': conf.ARRIVAL_STATS_ESTIMATE_TYPE,
            'lr': conf.ARRIVAL_STATS_LR,
            'z': conf.ARRIVAL_STATS_Z
        },
        'env': 'TtlCache-v0',
        'env_config': env_config,
        'disable_env_checking': True,
        # 'max_episode_len' is now controlled by the environment itself or default settings.
        # If your environment doesn't terminate, you might need to set 'horizon' or 'soft_horizon'.
    })

    # Create the agent
    agent = DehghanCacheAgent(config=config)

    try:
        print(f"Starting training, targeting {conf.NUM_EPISODES} episodes...")

        episodes_completed = 0
        start_time = time.time()

        # --- Modified Training Loop ---
        # This while loop correctly controls training for a specific number of episodes.
        # It calls agent.train() and then checks the 'episodes_total' from the results.
        while episodes_completed < conf.NUM_EPISODES:
            # Perform one iteration of training.
            # RLlib will collect a batch of data and perform a learning step.
            results = agent.train()

            # Get the total number of episodes completed so far.
            # Using .get() is safer in case the key is missing in some iteration.
            episodes_completed = results.get("episodes_total", 0)
            timesteps_total = results.get("timesteps_total", 0)
            mean_reward = results.get("episode_reward_mean", float('nan'))
            
            # Log progress
            print(f"Episodes: {episodes_completed}/{conf.NUM_EPISODES} | "
                  f"Timesteps: {timesteps_total} | "
                  f"Mean Reward: {mean_reward:.2f}")

        end_time = time.time()
        print(f"\nTraining finished after {episodes_completed} episodes.")
        print(f"Total training time: {end_time - start_time:.2f} seconds.")

    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")
    except Exception as e:
        print(f"\nAn error occurred during training: {e}")
    finally:
        # Clean up resources
        print("Cleaning up...")
        if 'agent' in locals() and agent:
            try:
                agent.stop()
                print("Agent stopped.")
            except Exception as e:
                print(f"Error stopping agent: {e}")

        if ray.is_initialized():
            try:
                ray.shutdown()
                print("Ray shut down.")
            except Exception as e:
                print(f"Error shutting down Ray: {e}")

        print("Cleanup complete. Exiting.")
        sys.exit(0)


if __name__ == "__main__":
    main()