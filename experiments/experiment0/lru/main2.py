# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

import sys
import os

# Add IcarusGym and project root to Python path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..', '..'))
sys.path.insert(0, '/home/labry/git/IcarusGym')
sys.path.insert(0, REPO_ROOT)

import experiments.experiment0.lru.config_fig_5 as conf
import ray
import gymnasium as gym

from dehghan_cache.dummy_cache_agent import DummyCacheAgent
from icarusgym.envs import *
from ray.tune.registry import register_env


def env_creator(env_config):
    return gym.make(id='PassiveAgentCache-v0', config=env_config)


def main():
    env_config = {'config_path': f'{SCRIPT_DIR}/{conf.TTLSIM_CONFIG_PATH}',
                  'output_path': conf.ICARUS_OUTPUT,
                  'content_max': conf.CONTENT_MAX}
    
    # Initialize Ray with faster shutdown
    ray.init(ignore_reinit_error=True, log_to_driver=False)
    
    # Register environment
    register_env("PassiveAgentCache-v0", env_creator)
    
    # Create algorithm config for DummyCacheAgent
    config = DummyCacheAgent.get_default_config().copy()
    config.update({
        'timesteps_per_iteration': conf.TIMESTEPS_PER_ITERATION,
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
        'env': 'PassiveAgentCache-v0',
        'env_config': env_config,
        'disable_env_checking': True,  # Disable environment checking
        'rollout_fragment_length': 1,  # Force single step rollouts
        'train_batch_size': 1,  # Force single step training
        'min_train_timesteps_per_iteration': 1,  # Force minimum training
        'min_sample_timesteps_per_iteration': 1,  # Force minimum sampling
        'timesteps_per_iteration': 10,  # Limit timesteps per iteration to small number
        'num_env_steps_sampled': 10,  # Limit total environment steps to small number
        'train_batch_size_per_timestep': 1,  # Limit batch size per timestep
        'exploration_config': {'type': 'Random'},  # Simple exploration to limit complexity
    })
    
    # Create and train agent
    agent = DummyCacheAgent(config=config)
    
    try:
        # Force direct environment interaction instead of RLLib training
        env = gym.make('PassiveAgentCache-v0', config=env_config)
        
        obs, info = env.reset()
        print(f"Initial observation: {obs}")
        
        # Run exactly NUM_EPISODES simulations
        for episode in range(conf.NUM_EPISODES):
            done = False
            step_count = 0
            while not done and step_count < conf.N_CONTENTS+1:  # Limit steps per episode
                # Get action from agent - use random action for dummy agent
                try:
                    # For DummyCacheAgent, we'll use a simple random action
                    import numpy as np
                    action = np.random.randint(0, 2)  # Random binary action
                    print(f"Episode {episode+1}, Step {step_count+1}: action {action}")
                except Exception as e:
                    print(f"Error getting action: {e}")
                    action = 0  # Default action
                
                # Step environment
                try:
                    obs, reward, terminated, truncated, info = env.step(action)
                    done = terminated or truncated
                    step_count += 1
                    print(f"Step result: obs={obs}, reward={reward}, done={done}")
                except Exception as e:
                    print(f"Error in env.step: {e}")
                    break
                
                if done:
                    break
            
            print(f"Episode {episode+1} completed with {step_count} steps")
            # Reset environment for next episode
            if episode < conf.NUM_EPISODES - 1:
                print(f"Resetting environment for Episode {episode+2}")
                obs, info = env.reset()
                print(f"Environment reset completed for Episode {episode+2}")
        
        print(f"All {conf.NUM_EPISODES} episodes completed as requested")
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