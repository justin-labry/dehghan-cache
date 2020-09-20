import ray
from ray.tune.registry import register_env

from dehghan_cache.dehghan_cache_agent import DehghanCacheAgent
from icarusgym.envs import *


def env_creator(env_config):
    return gym.make(id='CachingDehghan-v0', config=env_config)


def main():
    env_config = {'ttlsim_config_path': 'config.py',
                  'output': 'results.pickle',
                  'content_max': 64,
                  'ttl_max': 64,
                  'cache_size_max': 16}
    ray.init()
    register_env("CachingDehghan-v0", env_creator)
    agent = DehghanCacheAgent(config={'num_workers': 0, 'env_config': env_config}, env='CachingDehghan-v0')
    for i in range(5):
        results = agent.train()
        print(results)
    agent.stop()

    """
    env = gym.make(id='CachingDehghan-v0', config=env_config)
    episode_reward = 0
    done = False
    obs = env.reset()
    env.close()

    while not done:
        action = agent.compute_action(obs)
        obs, reward, done, info = env.step(action)
        episode_reward += reward
    """


if __name__ == "__main__":
    main()
