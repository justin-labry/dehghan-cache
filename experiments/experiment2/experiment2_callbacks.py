# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

from experiments.experiment1.experiment1_callbacks import *
from dehghan_cache.cost_function import compute_c
from dehghan_cache.utility_functions import BetaFairnessUtilityFunction


logger = logging.getLogger(__name__)


class Experiment2Callbacks(Experiment1Callbacks):
    @inheritdoc(Experiment1Callbacks)
    def on_episode_end(self, worker: RolloutWorker, base_env: BaseEnv, policies: Dict[str, Policy],
                       episode: MultiAgentEpisode, **kwargs):
        if self._episode_seq_num >= self._episode_measurement_begin:
            b = episode.last_info_for()['cache_size']
            epsilon = self._policy.config['epsilon']
            request_sum = np.sum(self._request_nums)
            ws = self._request_nums.astype(np.float) / float(request_sum)
            hs = np.array([float(self._hit_nums[i]) / float(self._request_nums[i])
                           if self._request_nums[i] > 0 else 0. for i in range(0, self._policy.n)])
            c = compute_c(self._c_type, self._c_coeff, b)
            beta = 0.
            us_beta_0 = np.array([BetaFairnessUtilityFunction.compute_u_(ws[i], hs[i], beta, epsilon)
                                  for i in range(1, self._policy.n)])
            beta = 1.
            us_beta_1 = np.array([BetaFairnessUtilityFunction.compute_u_(ws[i], hs[i], beta, epsilon)
                                  for i in range(1, self._policy.n)])
            u_sum_beta_0 = np.sum(us_beta_0)
            u_sum_beta_1 = np.sum(us_beta_1)
            # u_sum_beta_1 = np.sum(us_beta_1) - c
            np.savez(self._result_output_file_name, us_beta_0_=us_beta_0, us_beta_1=us_beta_1,
                     u_sum_beta_0=u_sum_beta_0, u_sum_beta_1=u_sum_beta_1)
        self._episode_seq_num += 1
