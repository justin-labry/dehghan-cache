import ray
from ray.rllib.agents.dqn import DQNTrainer
from ray.rllib.agents.a3c import A3CTrainer
from ray.rllib.agents.a3c import A2CTrainer
from dehghan_cache.dehghan_cache_agent import DehghanCacheAgent


if __name__ == "__main__":
    ray.init()
    # agent = A2CTrainer(config={"num_workers": 0}, env="CartPole-v0")
    agent = DehghanCacheAgent(config={"num_workers": 0}, env="CartPole-v0")
    results = agent.train()
    print(results)
