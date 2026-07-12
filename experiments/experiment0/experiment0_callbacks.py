# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

import logging
import numpy as np

from dehghan_cache.from_contribs.util import inheritdoc
from dehghan_cache.evaluation.dehghan_cache_callbacks import DehghanCacheCallbacks
from ray.rllib.env import BaseEnv
from ray.rllib.evaluation import MultiAgentEpisode, RolloutWorker
from ray.rllib.policy import Policy
from typing import Dict


logger = logging.getLogger(__name__)


class Experiment0Callbacks(DehghanCacheCallbacks):
    DEFAULT_CONFIG = {
        'episode_measurement_begin': 1,         # Episode number to begin performance measurement
        'result_output_file_name': 'results',  # Result output file name of callbacks
        'workload_n_warm_up': 0,               # Skip this many steps per episode (warm-up) before counting
    }

    @inheritdoc(DehghanCacheCallbacks)
    def __init__(self, legacy_callbacks_dict: Dict[str, callable] = None):
        super().__init__(legacy_callbacks_dict)
        self._episode_seq_num = 0
        self._request_nums = None
        self._hit_nums = None
        self._episode_measurement_begin = None
        self._result_output_file_name = None

    @inheritdoc(DehghanCacheCallbacks)
    def on_episode_start(self, worker: RolloutWorker, base_env: BaseEnv, policies: Dict[str, Policy],
                         episode: MultiAgentEpisode, **kwargs):
        super().on_episode_start(worker, base_env, policies, episode)
        if self._episode_seq_num == 0:
            # Array size is n+1 to accommodate content IDs from 0 to n (inclusive)
            # Content IDs typically range from 1 to n, but we include 0 for safety
            self._request_nums = np.zeros(shape=self._policy.n + 1, dtype=np.int32)
            self._hit_nums = np.zeros(shape=self._policy.n + 1, dtype=np.int32)
        self._episode_measurement_begin = self._policy.config['callbacks_config']['episode_measurement_begin']
        self._result_output_file_name = self._policy.config['callbacks_config']['result_output_file_name']
        self._workload_n_warm_up = self._policy.config['callbacks_config'].get('workload_n_warm_up', 0)
        # From the episode where measurement begins, reset stats so we only accumulate converged phase
        if self._episode_seq_num == self._episode_measurement_begin and self._request_nums is not None:
            self._request_nums.fill(0)
            self._hit_nums.fill(0)
            logger.info(f'Reset request/hit counters at episode {self._episode_seq_num} (measurement begin).')
        self._steps_this_episode = 0
        logger.info(f'Episode {self._episode_seq_num} started. Measurement begins at episode {self._episode_measurement_begin}, warm-up steps={self._workload_n_warm_up}')

    @inheritdoc(DehghanCacheCallbacks)
    def on_episode_step(self, worker: RolloutWorker, base_env: BaseEnv, episode: MultiAgentEpisode, **kwargs):
        if self._episode_seq_num >= self._episode_measurement_begin:
            # Track call count for debugging
            if not hasattr(self, '_step_call_count'):
                self._step_call_count = 0
            self._step_call_count += 1
            self._steps_this_episode = getattr(self, '_steps_this_episode', 0) + 1
            # Skip warm-up steps in this episode (do not count toward hit_probs)
            if self._steps_this_episode <= self._workload_n_warm_up:
                return

            # Try to get last observation and info
            try:
                # Handle both old MultiAgentEpisode and new EpisodeV2
                last_info = episode.last_info_for() if hasattr(episode, 'last_info_for') else None
                
                # For EpisodeV2, get observation from _agent_collectors
                if hasattr(episode, '_agent_collectors'):
                    # Get the default agent's collector
                    agent_ids = episode.get_agents()
                    
                    if len(agent_ids) == 0:
                        return
                    
                    agent_id = agent_ids[0]  # Get first (and only) agent in single-agent environment
                    
                    # Access the agent's collector to get observations
                    if agent_id in episode._agent_collectors:
                        collector = episode._agent_collectors[agent_id]
                        
                        # Get observations from collector.buffers['obs']
                        if hasattr(collector, 'buffers') and 'obs' in collector.buffers:
                            obs_buffer = collector.buffers['obs']
                            if len(obs_buffer) > 0 and len(obs_buffer[0]) > 0:
                                # Get the last observation
                                last_obs = obs_buffer[0][-1]  # buffers['obs'] is a list of lists
                            else:
                                return
                        else:
                            return
                    else:
                        return
                # For old API
                elif hasattr(episode, 'last_observation_for'):
                    last_obs = episode.last_observation_for()
                else:
                    if not hasattr(self, '_warned_no_obs'):
                        logger.warning('Could not determine episode API version')
                        self._warned_no_obs = True
                    return
                
                # Skip if this is the first step after reset (last_info is None)
                if last_info is None:
                    return
                
                # Extract content ID and hit status from observation
                # Handle different observation structures:
                # TtlCache-v0: [env_time, content_id, weight, size, r, hit, ...]  (6+ elements)
                # PassiveAgentCache-v0: [env_time, content_id, hit]  (3 elements)
                i = int(last_obs[1])
                
                # Validate content ID is within bounds
                if i < 0 or i > self._policy.n:
                    if not hasattr(self, '_warned_content_id_range'):
                        logger.warning(f'Content ID {i} is out of range [0, {self._policy.n}]')
                        self._warned_content_id_range = True
                    return
                
                # Check if hit information is available
                if len(last_obs) >= 3:
                    # Hit information at index 2 for PassiveAgentCache-v0
                    # or index 5 for TtlCache-v0
                    if len(last_obs) > 5:
                        hit = last_obs[5]  # TtlCache-v0
                    else:
                        hit = last_obs[2]  # PassiveAgentCache-v0
                else:
                    # No hit information available
                    if not hasattr(self, '_warned_no_hit'):
                        logger.warning('Observation does not contain hit information')
                        self._warned_no_hit = True
                    return
                
                # Update statistics
                self._request_nums[i] += 1
                if hit:
                    self._hit_nums[i] += 1
                    
            except (AttributeError, TypeError, IndexError) as e:
                if not hasattr(self, '_warned_no_obs'):
                    logger.warning(f'Could not get last observation in on_episode_step: {type(e).__name__}: {e}')
                    self._warned_no_obs = True
            except Exception as e:
                if not hasattr(self, '_warned_no_obs'):
                    logger.error(f'Unexpected error in on_episode_step: {type(e).__name__}: {e}')
                    import traceback
                    logger.error(f'Traceback: {traceback.format_exc()}')
                    self._warned_no_obs = True

    @inheritdoc(DehghanCacheCallbacks)
    def on_episode_end(self, worker: RolloutWorker, base_env: BaseEnv, policies: Dict[str, Policy],
                       episode: MultiAgentEpisode, **kwargs):
        # Check if this is a passive environment (no per-content data collected)
        is_passive = not hasattr(self, '_step_call_count') or (hasattr(self, '_step_call_count') and sum(self._request_nums) == 0)
        
        if self._episode_seq_num >= self._episode_measurement_begin:
            # Compute per-content cache hit ratios from tracked statistics
            is_ = []
            hit_ratios = []
            utilities = []
            
            logger.info(f'Computing per-content cache hit ratios and utilities...')
            
            # Determine actual N_CONTENTS from config (policy.n might be n+1 due to index 0)
            # Content IDs in Zipf workloads range from 1 to N_CONTENTS
            n_contents = self._policy.config.get('n', self._policy.n - 1)
            if n_contents <= 0:
                n_contents = self._policy.n
            for i in range(1, n_contents + 1):
                # Calculate cache hit ratio for content i
                req = self._request_nums[i]
                hits = self._hit_nums[i]
                if req == 0:
                    hit_ratio = 0.0
                elif req == 1:
                    # First (and only) request is always a miss
                    hit_ratio = 0.0
                else:
                    # Correct for "first request always miss": steady-state hit rate
                    hit_ratio = float(hits) / float(req - 1)
                    hit_ratio = min(1.0, hit_ratio)
                try:
                    utility = self._policy.utility_function.compute_u(i, hit_ratio)
                except Exception as e:
                    # Silently set utility to 0 for errors (mostly for hit_ratio=0.0)
                    utility = 0.0
                    # Only log first error for debugging
                    if not hasattr(self, '_utility_error_logged'):
                        logger.debug(f'Utility calculation error (will skip further warnings): {e}')
                        self._utility_error_logged = True
                
                is_.append(i)
                hit_ratios.append(hit_ratio)
                utilities.append(utility)
            
            # Convert to numpy arrays
            is_ = np.array(is_, dtype=np.int32)
            hit_ratios = np.array(hit_ratios, dtype=np.float64)
            utilities = np.array(utilities, dtype=np.float64)
            
            # Calculate statistics
            mean_hit_ratio = np.mean(hit_ratios) if len(hit_ratios) > 0 else 0.0
            total_utility = np.sum(utilities) if len(utilities) > 0 else 0.0

            # BUG-7 (option a): max-min fairness metric = min_i h_i. Restrict to
            # actually-measured contents (req > 1); contents with <=1 request have an
            # artificial 0.0 hit ratio that would otherwise force min_hit_ratio to 0.
            req_counts = np.asarray(self._request_nums[1:n_contents + 1])
            measured = req_counts > 1
            min_hit_ratio = float(np.min(hit_ratios[measured])) if np.any(measured) else 0.0

            logger.info(f'Episode {self._episode_seq_num}: '
                       f'Contents tracked: {len(is_)}/{n_contents}, '
                       f'Mean hit ratio: {mean_hit_ratio:.4f}, '
                       f'Min hit ratio: {min_hit_ratio:.4f}, '
                       f'Total utility: {total_utility:.4f}')
            
            # For passive environments, try to get statistics from result.pickle
            # if is_passive:
            #     logger.info('Passive environment: Attempting to read statistics from result.pickle')
            #     try:
            #         import pickle
            #         env_config = self._policy.config.get('env_config', {})
            #         result_pickle_path = env_config.get('output_path', 'result.pickle')
                    
            #         with open(result_pickle_path, 'rb') as f:
            #             results = pickle.load(f)
                    
            #         if len(results) > 0:
            #             experiment_config, experiment_result = results[-1]
            #             cache_hit_ratio = experiment_result.get('CACHE_HIT_RATIO', {})
            #             mean_hit_ratio_from_icarus = cache_hit_ratio.get('MEAN', 0.0)
                        
            #             logger.info(f'Icarus result: Mean cache hit ratio = {mean_hit_ratio_from_icarus:.4f}')
            #             logger.warning('Note: Per-content hit ratios are not available in passive environments.')
            #             logger.warning('Only overall mean cache hit ratio from Icarus simulation is saved.')
                        
            #             # Update statistics with Icarus data
            #             mean_hit_ratio = mean_hit_ratio_from_icarus
            #             total_utility = 0.0  # Cannot calculate utility without per-content data
            #     except Exception as e:
            #         logger.error(f'Error reading result.pickle: {e}')
            
            # Save per-content statistics to npz file
            np.savez(self._result_output_file_name, 
                    is_=is_,
                    hit_probs=hit_ratios,
                    hit_probs_utility=utilities,
                    request_counts=self._request_nums[1:n_contents + 1],
                    hit_counts=self._hit_nums[1:n_contents + 1],
                    mean_cache_hit_ratio=mean_hit_ratio,
                    min_hit_ratio=min_hit_ratio,
                    total_utility=total_utility)
            
            logger.info(f'Saved per-content results to {self._result_output_file_name}.npz')
            logger.info(f'Saved arrays: is_ (shape={is_.shape}), '
                       f'hit_probs (shape={hit_ratios.shape}), '
                       f'hit_probs_utility (shape={utilities.shape})')
        
        self._episode_seq_num += 1
        logger.info('alpha: {}'.format((self._policy._alpha)))
