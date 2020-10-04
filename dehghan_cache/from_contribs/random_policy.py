# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

import gym
import h5py
import logging
import numpy as np

from ray.rllib.policy.policy import Policy
from ray.rllib.utils.annotations import override, DeveloperAPI


logger = logging.getLogger(__name__)


class RandomPolicy(Policy):
    """class that provides random action as a RLlib policy
    """

    @DeveloperAPI
    def __init__(self, observation_space: gym.Space, action_space: gym.Space, config: dict):
        """Constructor of Dehghan's TTL Cache policy object

        :param observation_space: Observation space of environments
        :param action_space: Action space of environments
        :param config: Dictionary that includes configuration parameters
        """

        super().__init__(observation_space, action_space, config)

    @override(Policy)
    def compute_actions(self, obs_batch: list or np.ndarray,
                        state_batches: list or np.ndarray = None,
                        prev_action_batch: list or np.ndarray = None,
                        prev_reward_batch: list or np.ndarray = None,
                        info_batch: list = None,
                        episodes: list = None,
                        explore: bool = None,
                        timestep: int = None,
                        **kwargs) -> tuple:
        """Computes actions for given batch of observations. The explanation of the parameters and return are copied
        from ray.rllib.policy.policy module

        :param obs_batch: Batch of observations
        :param state_batches: List of RNN state input batches, if any
        :param prev_action_batch: Batch of previous action values
        :param prev_reward_batch: Batch of previous reward
        :param info_batch: Batch of info objects
        :param episodes: MultiAgentEpisode for each obs in obs_batch. This provides access to all of the internal
        episode state, which may be useful for model-based or multiagent algorithms.
        :param explore: Whether to pick an exploitation or exploration action
        (default: None -> use self.config['explore'])
        :param timestep: The current (sampling) time step.
        :return: Tuple that includes actions, state_outs, and info.
        actions (np.ndarray): Batch of output actions, with shape like [BATCH_SIZE, ACTION_SHAPE]
        state_outs (np.ndarray): list of RNN state output batches, if any, with shape like [STATE_SIZE, BATCH_SIZE]
        info (dict): dictionary of extra feature batches, if any, with shape like {"f1": [BATCH_SIZE, ...],
        "f2": [BATCH_SIZE, ...]}
        """

        actions = [self.action_space.sample() for _ in obs_batch]
        return actions, [], {}

    @override(Policy)
    def learn_on_batch(self, sample_batch: list):
        """Conducts gradient method to update TTL that corresponds to observation in sample batch

        :param sample_batch: List of SampleBatch objects
        :return: Dictionary of extra metadata about learning
        """

        return {}

    @override(Policy)
    def get_weights(self) -> tuple:
        """Returns model weights (current state values of control algorithm)

        :return: Tuple of current state vectors of contents (_ws, _ss, _hs, _ts, _ks), cache size (_b), and
        lagrange multiplier (_alpha)
        """

        return ()

    @override(Policy)
    def set_weights(self, weights: tuple):
        """Sets model weights (current state values of control algorithm)

        :param weights: Tuple of current state vectors of contents (_ws, _ss, _hs, _ts, _ks), cache size (_b), and
        Lagrange multiplier (_alpha)
        """

        pass

    @override(Policy)
    def export_model(self, export_dir: str):
        """Exports policy as HDF5 file to local directory for serving

        :param export_dir: Local writable directory
        """

        with h5py.File(export_dir, 'w') as f:
            pass

    @override(Policy)
    def export_checkpoint(self, export_dir: str):
        """Exports policy as JSON document to local directory for serving

        :param export_dir: Local writable directory
        """

        pass

    @override(Policy)
    def import_model_from_h5(self, import_file: str):
        """Imports policy from local HDF5 file

        :param import_file: Local readable file
        """

        pass
