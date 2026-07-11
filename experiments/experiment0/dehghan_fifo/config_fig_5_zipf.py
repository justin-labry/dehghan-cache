# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

import numpy as np

from collections import deque
from experiments.experiment0.experiment0_callbacks import Experiment0Callbacks
from icarus.util import Tree


# ============================== CONSTANTS FOR MAIN ROUTINE ==============================
# 예전 좋은 곡선(results_fifo_fig_5_zipf_numerical_dehghan_gamma_ie08_300_250_primal_dual.png)에 가깝게:
# primal-dual + LR_GAMMA=1e-8 + 측정 시작 250 에피소드 근처를 맞춤.
NUM_EPISODES = 600    # Number of episodes to evaluate (250 이후 충분히 길게 두는 것을 권장)
# ========================================================================================

# ============================== CONSTANTS FOR ICARUSGYM ACTUAL ENVIRONMENT ==============================
N_CONTENTS = 10000                      # Number of contents (actual content IDs: 1 to N_CONTENTS)
WORKLOAD_N_WARM_UP = 10               # Number of sessions during warm-up period of simulation
WORKLOAD_N_MEASURED = N_CONTENTS * 50   # Number of sessions after warm-up period of simulation
WORKLOAD_NAME = 'STATIONARY'            # Workload name
ALPHA = 0.8                             # Alpha parameter
BETA = 0.                               # Beta parameter
RATE = 1.                               # Rate parameter
CACHE_RATIO = 0.1                       # Ratio of cache per number of contents

# Size of sliding time window within which the hit probabilities are computed
TAU = 1.

DEFAULT_WEIGHT = 1.     # Default weight of content
DEFAULT_SIZE = 1.       # Default size of content
# FIFO 유틸(Section VI, Dehghan et al.)은 non-reset TTL 모델과 짝을 이룸. True로 두면 LRU식 h=1-e^{-λt}를 쓰게 되어
# FIFO 수치해(hit_probs_utility)와 물리/목표가 어긋남. LRU 실험과 동일하게 True 쓰면 안 됨.
IS_RESET = False        # FIFO: non-reset (정책 _compute_h Eq.(1) + 시뮬 cache_policy 일치)
# ========================================================================================================

# ============================== CONSTANTS FOR ICARUSGYM ENVIRONMENT ==============================
TTLSIM_CONFIG_PATH = 'config_fig_5_zipf.py'     # Config file name for icarus-sim
ICARUS_OUTPUT = 'result3.pickle'                 # Icarus simulation output
TTL_MAX = np.inf                                # Maximum TTL values
CONTENT_MAX = N_CONTENTS                        # Maximum content ID (1-based: 1 to N_CONTENTS)
CACHE_SIZE_MAX = int(CONTENT_MAX * CACHE_RATIO)  # Maximum cache size (rounded to integer)
# =================================================================================================

# ============================== CONSTANTS FOR AGENT ==============================
TIMESTEPS_PER_ITERATION = WORKLOAD_N_MEASURED                   # Number of timesteps per iteration
CALLBACKS = Experiment0Callbacks                                # Callbacks class for logging custom performance metrics
EPISODE_MEASUREMENT_BEGIN = 550                                 # 파일명 300_250 과 맞춤 (250부터 hit 누적)
RESULT_OUTPUT_FILE_NAME = 'results_dehghan_fifo_fig_5_zipf'     # Result output file name of callbacks

# Type of gradient update algorithm: 'primal', 'dual', and 'primal-dual'. Default is 'primal-dual'
ALG_TYPE = 'dual'

UTILITY_TYPE = 'fifo'   # Type of utility function

# Input value of utility function: 'hit-probability' and 'hit-rate'. Default is 'hit-probability'
UTILITY_INPUT = 'hit-probability'

UTILITY_BETA = 0.       # Beta parameter for beta-fairness utility function
UTILITY_W_NORM = 0.     # Weight normalization parameter for utility function
N = N_CONTENTS          # Number of contents
W_0 = DEFAULT_WEIGHT    # Initial weight of each content
S_0 = DEFAULT_SIZE      # Initial size of each content
B_0 = N * CACHE_RATIO   # Initial size of cache
T_0 = 1.                # Initial time-to-live (TTL) value for unseen content

# Type of cost for extra storage: 'linear', 'cubic', 'square', and 'exponential' ('exp'). Default is 'linear'
C_TYPE = 'linear'

C_COEFF = 0.01      # Coefficient of cost function for extra storage
LR_K = 0.001        # TTL update rate for each content
# 예전 gamma_ie08 설정: 라그랑주 승수(alpha)를 천천히 맞추면 수치해에 가까워지는 경우가 많음.
# 너무 크면(1e-3) 제약 ∑ s_i h_i = b 주변에서 진동/편차가 커질 수 있음.
LR_GAMMA = 1e-8     # Update rate for Lagrange multiplier (per batch); was 1e-3 for faster but noisier runs

# Type of weight preprocessing: 'none', 'lambda-as-w', and 'lambda-weighted'. 'none' means that weight is used as it is
# received from environment. 'lambda-as-w' means that arrival rate is used as weight instead of the one received from
# environment. 'lambda-weighted' means that weight is re-weighted by arrival rate. In short, w = lambda * w. Default is
# 'none'
W_PREPROCESS_TYPE = 'lambda-as-w'

EPSILON = 1e-9      # Small instead-of-zero value used for avoiding divide-by-zero error

# Whether cache size is elastic or not. True means 'elastic', and False means 'fixed'. If cache size is elastic,
# agent control not only TTL values, but also cache size. If it is fixed, agent controls only TTL values
IS_ELASTIC_B = False

# Cache size update interval. 0 means that cache size is updated for each action. This setting is effective when
# is_elastic_b parameter is True
B_UPDATE_INTERVAL = 0.

# Type of arrival (lambda) statistics: 'inter-arrival-time', 'arrival-rate', and 'zipf'. 'inter-arrival-time' means
# that lambda is indirectly estimated by estimating the average of inter-arrival time. 'arrival-rate' means that lambda
# is directly estimated by dividing the number of arrivals by time. 'zipf' means that lambda follows Zipf distribution
# with 1 / i^{z} where i is content ID and z is skewness parameter. Default is 'inter-arrival-time'
ARRIVAL_STATS_TYPE = 'zipf'

# Type of estimation: 'moving-average', 'total-average', and 'unbiased sampling'. 'unbiased-sampling' means that
# inter-arrival time is estimated by unbiased sampling of remaining TTL in cache as described in Section VII-D in
# ref. 1. Note that 'unbiased-sampling' is effective only for 'inter-arrival-time' statistics type
ARRIVAL_STATS_ESTIMATE_TYPE = 'unbiased-sampling'

ARRIVAL_STATS_LR = 0.01     # Update rate for arrival estimate. Effective for 'moving-average' estimate type
ARRIVAL_STATS_Z = 0.8       # Skewness parameter. Effective only for 'zipf' statistics type
# =================================================================================

# ============================== CONSTANTS FOR ICARUSGYM ACTUAL ENVIRONMENT ==============================
LOG_LEVEL = 'INFO'  # Output level of logging package

# Indicates whether simulation is run in parallel, or not (It should be 'False' for IcarusGym)
PARALLEL_EXECUTION = False

RESULTS_FORMAT = 'PICKLE'               # Format of output file
N_REPLICATIONS = 1                      # Number of replicated run of each simulation scenario
CACHING_GRANULARITY = 'OBJECT'
DATA_COLLECTORS = ['CACHE_HIT_RATIO']   # Specifies data collectors active in simulation
# ========================================================================================================

# ============================== EXPERIMENT SETTINGS FOR ICARUSGYM ACTUAL ENVIRONMENT ==============================
# Create experiment queue object (double ended queue)
EXPERIMENT_QUEUE = deque()

# Build experiment objects with respect to varying options
experiment = Tree()

experiment['topology']['name'] = 'PATH'             # Specifies network topology
experiment['topology']['n'] = 3                     # Number of nodes
experiment['topology']['delay'] = 10.               # Transmission delay of every link in topology
experiment['workload']['name'] = WORKLOAD_NAME      # Workload name
experiment['workload']['n_contents'] = N_CONTENTS   # Number of contents

# Number of sessions during warm-up period of simulation. '0' means there is no warm-up period
experiment['workload']['n_warmup'] = WORKLOAD_N_WARM_UP

# Number of sessions after warm-up period of simulation. The number should be at least (workload_rate * strategy_t)
experiment['workload']['n_measured'] = WORKLOAD_N_MEASURED

experiment['workload']['rate'] = RATE                   # Workload generation rate
experiment['workload']['alpha'] = ALPHA                 # Alpha parameter of workload generator
experiment['content_placement']['name'] = 'UNIFORM'     # Specifies content source deployment
experiment['cache_placement']['name'] = 'UNIFORM'       # Specifies cache placement

# Size of cache in each node. If experiment['workload']['n_contents'] == 100 and
# experiment['cache_placement']['network_cache'] == 0.05, the cache size of each node becomes 5
experiment['cache_placement']['network_cache'] = CACHE_RATIO

experiment['strategy']['name'] = 'ICARUSGYM_LCE'              # Specifies cache strategy
experiment['strategy']['tau'] = TAU                         # Tau parameter of self-act LCE strategy
experiment['strategy']['default_weight'] = DEFAULT_WEIGHT   # Default weight of contents
experiment['strategy']['default_size'] = DEFAULT_SIZE       # Default size of contents
experiment['strategy']['content_max'] = CONTENT_MAX         # add by labry
experiment['cache_policy']['name'] = 'ICARUSGYM_TTL'          # Specifies cache policy

# Indicates TTL is reset when a content is hit. If it is True, the expiration time is extended for each cache hit
experiment['cache_policy']['is_reset'] = IS_RESET

experiment['cache_policy']['epsilon_b'] = 0.2   # Specifies marginal cache size ratio

# Add default weight and size for observations (passed from strategy config)
experiment['cache_policy']['default_weight'] = DEFAULT_WEIGHT
experiment['cache_policy']['default_size'] = DEFAULT_SIZE

experiment['desc'] = ('Line topology with a single router - ' + 'strategy: %s / cache policy: %s' %
                      (str(experiment['strategy']['name']), str(experiment['cache_policy']['name'])))
EXPERIMENT_QUEUE.append(experiment)
# ==================================================================================================================

