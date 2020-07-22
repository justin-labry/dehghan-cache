import gym
import h5py
import json
import numpy as np

from ray.rllib.policy.policy import Policy
from ray.rllib.utils.annotations import override, DeveloperAPI


class DehghanCachePolicy(Policy):
    """class that implements Dehghan's utility driven caching algorithm as a RLlib policy
    """

    @DeveloperAPI
    def __init__(self, observation_space: gym.Space, action_space: gym.Space, config: dict, n_content: int,
                 alg_type: str = 'primal-dual', is_reset: bool = False):
        self._n_content = n_content + 1
        self._ts = np.zeros(shape=(self._n_content, ), dtype=np.float)
        self._alpha = 0
        self._alg_type = alg_type
        self._is_reset = is_reset
        self._learn_on_batch = {
            'primal': lambda obs_batch: self._learn_on_batch_primal(obs_batch),
            'dual': lambda obs_batch: self._learn_on_batch_dual(obs_batch),
            'primal-dual': lambda obs_batch: self._learn_on_batch_primal_dual(obs_batch),
        }
        self._checkpoint_json_indent = config['checkpoint_json_indent']
        super().__init__(observation_space, action_space, config)

    @override(Policy)
    def compute_actions(self,
                        obs_batch,
                        state_batches=None,
                        prev_action_batch=None,
                        prev_reward_batch=None,
                        info_batch=None,
                        episodes=None,
                        explore=None,
                        timestep=None,
                        **kwargs):

        actions = np.array([self.action_space.sample() for _ in range(0, obs_batch.count)])
        return actions, [], {}

    @override(Policy)
    def learn_on_batch(self, obs_batch):
        return self._learn_on_batch[self._alg_type](obs_batch)

    @override(Policy)
    def get_weights(self) -> tuple:
        return self._ts, self._alpha

    @override(Policy)
    def set_weights(self, weights: tuple):
        self._ts = weights[0]
        self._alpha = weights[1]

    @override(Policy)
    def export_model(self, export_dir: str):
        with h5py.File(export_dir, 'w') as f:
            f['/deghghan_cache_policy/ts'] = self._ts
            f['/deghghan_cache_policy/alpha'] = np.array([self._alpha])
            f['/deghghan_cache_policy'].attrs['alg_type'] = self._alg_type
            f['/deghghan_cache_policy'].attrs['is_reset'] = self._is_reset

    @override(Policy)
    def export_checkpoint(self, export_dir):
        t_tuples = list(map(lambda i_: (i_, self._ts[i_]),
                            list(filter(lambda i: self._ts[i] > 0, range(0, self._n_content)))))
        checkpoint = {'is': [str(x[0]) for x in t_tuples],
                      'ts': [str(x[1]) for x in t_tuples],
                      'alpha': str(self._alpha)}
        with open(export_dir, 'w') as f:
            json.dump(checkpoint, f, indent=self._checkpoint_json_indent)

    @override(Policy)
    def import_model_from_h5(self, import_file):
        with h5py.File(import_file, 'r') as f:
            self._ts = f['/deghghan_cache_policy/ts'] = self._ts
            self._alpha = f['/deghghan_cache_policy/alpha'][0]
            self._alg_type = f['/deghghan_cache_policy'].attrs['alg_type']
            self._is_reset = f['/deghghan_cache_policy'].attrs['is_reset']

    def _learn_on_batch_primal(self, obs_batch):
        return {}

    def _learn_on_batch_dual(self, obs_batch):
        return {}

    def _learn_on_batch_primal_dual(self, obs_batch):
        return {}
