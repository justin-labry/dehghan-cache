# Author: Sae Hyong Park <labry@etri.re.kr>
# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>
# Modified by Gemini to control training by the number of episodes.

import sys
import os
import time
import gymnasium as gym

# Add IcarusGym and project root to Python path
# Please adjust these paths if your project structure is different.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..', '..'))
sys.path.insert(0, '/home/labry/git/IcarusGym')
sys.path.insert(0, REPO_ROOT)

import experiments.experiment0.lru.config_fig_5 as conf
import ray

from dehghan_cache.dummy_cache_agent import DummyCacheAgent
from icarusgym.envs import *
from ray.tune.registry import register_env


def env_creator(env_config):
    """Custom environment creator function for Ray."""
    return gym.make(id='PassiveAgentCache-v0', config=env_config)


def main():
    """Main function to set up and run the training."""
    env_config = {
        'config_path': f'{SCRIPT_DIR}/{conf.TTLSIM_CONFIG_PATH}',
        'output_path': conf.ICARUS_OUTPUT,
        'content_max': conf.CONTENT_MAX
    }

    # Initialize Ray
    import logging
    logging.basicConfig(level=logging.INFO)
    ray.init(ignore_reinit_error=True, log_to_driver=False)

    # Register the custom environment
    register_env("PassiveAgentCache-v0", env_creator)

    # --- Configuration Changes ---
    # Configure RLlib to complete full episodes so callbacks are properly triggered
    config = {
        'callbacks': conf.CALLBACKS,
        'callbacks_config': {
            'episode_measurement_begin': conf.EPISODE_MEASUREMENT_BEGIN,
            'result_output_file_name': conf.RESULT_OUTPUT_FILE_NAME
        },
        'utility_type': conf.UTILITY_TYPE,
        'utility_config': {
            'input': conf.UTILITY_INPUT,
            'beta': conf.UTILITY_BETA
        },
        'n': conf.N,
        'w_0': conf.W_0,
        's_0': conf.S_0,
        'c_type': conf.C_TYPE,
        'c_coeff': conf.C_COEFF,
        'w_preprocess_type': conf.W_PREPROCESS_TYPE,
        'arrival_rate_estimate_type': conf.ARRIVAL_RATE_ESTIMATE_TYPE,
        'arrival_rate_estimate_config': {
            'lr': conf.LR_ARRIVAL_RATE
        },
        'env_config': env_config,
        'disable_env_checking': True,
        'num_workers': 0,  # Use local worker only
        'framework': 'torch',
        # Allow RLlib to complete full episodes for callbacks to work
        'rollout_fragment_length': conf.WORKLOAD_N_MEASURED,  # Complete full episodes
        'batch_mode': 'complete_episodes',  # Ensure episodes are completed
    }

    # Create the agent
    agent = DummyCacheAgent(config=config, env='PassiveAgentCache-v0')

    try:
        print(f"Starting training, targeting {conf.NUM_EPISODES} episodes...")

        episodes_completed = 0
        start_time = time.time()

        # --- Modified Training Loop ---
        # This while loop correctly controls training for a specific number of episodes.
        while episodes_completed < conf.NUM_EPISODES:
            # Perform one iteration of training.
            results = agent.train()

            # Get the total number of episodes completed so far.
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
