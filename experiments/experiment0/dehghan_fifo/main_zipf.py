# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>
# Modified by Gemini to control training by the number of episodes.

import sys
import os
import time

# Add IcarusGym and project root to Python path
# Please adjust these paths if your project structure is different.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..', '..'))
sys.path.insert(0, '/home/labry/git/IcarusGym')
sys.path.insert(0, REPO_ROOT)

import experiments.experiment0.dehghan_fifo.config_fig_5_zipf as conf
import ray
import gymnasium as gym

from dehghan_cache.dehghan_cache_agent import DehghanCacheAgent, validate_config
from icarusgym.envs import *
from ray.tune.registry import register_env


def env_creator(env_config):
    """Custom environment creator function for Ray."""
    return gym.make(id='TtlCache-v0', config=env_config)


def main():
    """Main function to set up and run the training."""
    # Configure logging to reduce verbosity
    import logging
    logging.basicConfig(level=logging.INFO)
    logging.getLogger('icarusgym').setLevel(logging.WARNING)
    logging.getLogger('icarus').setLevel(logging.WARNING)
    logging.getLogger('dehghan_cache').setLevel(logging.WARNING)
    logging.getLogger('experiments').setLevel(logging.INFO)
    logging.getLogger('root').setLevel(logging.WARNING)
    logging.getLogger('icarusgym_actual_env').setLevel(logging.INFO)
    
    env_config = {
        'config_path': f'{SCRIPT_DIR}/{conf.TTLSIM_CONFIG_PATH}',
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
    # Configure RLlib to properly handle episodes
    config = DehghanCacheAgent.get_default_config().copy()
    config.update({
        'callbacks': conf.CALLBACKS,
        'callbacks_config': {
            'episode_measurement_begin': conf.EPISODE_MEASUREMENT_BEGIN,
            'result_output_file_name': conf.RESULT_OUTPUT_FILE_NAME,
            'workload_n_warm_up': conf.WORKLOAD_N_WARM_UP,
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
        # Ensure episodes complete properly
        'rollout_fragment_length': conf.WORKLOAD_N_WARM_UP + conf.WORKLOAD_N_MEASURED,  # Complete full episodes (incl. warm-up)
        'batch_mode': 'complete_episodes',  # Wait for full episodes to complete
    })

    # FIFO는 non-reset, LRU는 reset 이어야 함(utility_type과 is_reset 일치). 설정 실수 시 여기서 보정.
    validate_config(config)

    # Create the agent
    agent = DehghanCacheAgent(config=config)

    try:
        print(f"Starting training, targeting {conf.NUM_EPISODES} episodes...")

        episodes_completed = 0
        start_time = time.time()

        # --- Modified Training Loop ---
        # Run for a fixed number of training iterations
        # Each iteration may complete multiple episodes depending on configuration
        iteration_count = 0
        max_iterations = conf.NUM_EPISODES * 2  # Safety limit
        
        while episodes_completed < conf.NUM_EPISODES and iteration_count < max_iterations:
            # Perform one iteration of training.
            iteration_count += 1
            results = agent.train()

            # Get the total number of episodes completed so far.
            # Try multiple keys for compatibility with different RLlib versions
            episodes_completed = (results.get("episodes_total", 0) or 
                                 results.get("episodes_this_iter", 0) or
                                 results.get("num_episodes_lifetime", 0) or
                                 iteration_count)
            timesteps_total = results.get("timesteps_total", 0)
            mean_reward = results.get("episode_reward_mean", float('nan'))
            
            # Log progress
            print(f"Iteration {iteration_count}: Episodes: {episodes_completed}/{conf.NUM_EPISODES} | "
                  f"Timesteps: {timesteps_total} | "
                  f"Mean Reward: {mean_reward:.2f}")
            
            # If episodes_total is stuck at 0 or not updating, use iteration count
            if iteration_count >= 2 and episodes_completed == 0:
                print(f"Warning: episodes_total not updating, using iteration count instead")
                episodes_completed = iteration_count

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

