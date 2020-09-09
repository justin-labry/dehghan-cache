import ray
from ray.rllib.agents.dqn import DQNTrainer
from ray.rllib.agents.a3c import A3CTrainer
from ray.rllib.agents.a3c import A2CTrainer
from ray.tune.registry import register_env

from dehghan_cache.dehghan_cache_agent import DehghanCacheAgent
from icarusgym.envs import *


def env_creator(env_config):
    return gym.make(id='CachingDehghan-v0', config=env_config)


if __name__ == "__main__":
    ray.init()
    # agent = A2CTrainer(config={"num_workers": 0}, env="CartPole-v0")
    # agent = DehghanCacheAgent(config={"num_workers": 0}, env="CartPole-v0")
    env_config = {'ttlsim_config_path': 'config.py',
                  'output': 'results.pickle',
                  'content_max': 64,
                  'ttl_max': 64,
                  'cache_size_max': 16}
    register_env("CachingDehghan-v0", env_creator)
    agent = DehghanCacheAgent(config={'num_workers': 0, 'env_config': env_config}, env='CachingDehghan-v0')
    results = agent.train()
    print(results)
