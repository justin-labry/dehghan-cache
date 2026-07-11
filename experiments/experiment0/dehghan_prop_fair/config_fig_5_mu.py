# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

import numpy as np

from collections import deque
from experiments.experiment0.experiment0_callbacks import Experiment0Callbacks
from icarus.util import Tree


# ============================== CONSTANTS FOR MAIN ROUTINE ==============================
# 500 에피소드, 400~500 구간만 측정 (alpha 수렴 충분 후 수치 해에 더 가깝게)
NUM_EPISODES = 500   # Number of episodes to evaluate
# ========================================================================================

# ============================== CONSTANTS FOR ICARUSGYM ACTUAL ENVIRONMENT ==============================
N_CONTENTS = 10000                       # Number of contents (actual content IDs: 1 to N_CONTENTS)
WORKLOAD_N_WARM_UP = N_CONTENTS * 3      # Warm-up sessions per episode (not counted toward hit_probs)
WORKLOAD_N_MEASURED = N_CONTENTS * 20    # Measured sessions per episode (50→20으로 단축)
WORKLOAD_NAME = 'STATIONARY'            # Workload name
ALPHA = 0.8                             # Alpha parameter
BETA = 0.                               # Beta parameter
RATE = 1.                               # Rate parameter
# PF: h_i = min(1, w_i * b). Zipf(0.8)에서 rank 100 기준 1/w_100 ≈ 1670 → b≥1670이면 file index 10^2 이하가 10^0.
# 테스트(로직 검토 전): 아래처럼 올리면 시뮬에서 top 100이 10^0 나오는지 확인 가능. 수치 해는 compute_hit_probs.py 의 bs 동일하게.
# CACHE_RATIO 더 올리기(0.8 등): 0.5에서도 수치 해와 차이가 크면 남은 차이는 로직/환경 쪽일 가능성 큼. 선택적.
# CACHE_RATIO = 0.2   # b=2000
CACHE_RATIO = 0.5   # b=5000
# CACHE_RATIO = 0.1   # 기본 (b=1000)

# Size of sliding time window within which the hit probabilities are computed
TAU = 1.

DEFAULT_WEIGHT = 1.     # Default weight of content
DEFAULT_SIZE = 1.       # Default size of content
IS_RESET = True         # Whether the cache policy is reset or non-reset
# ========================================================================================================

# ============================== CONSTANTS FOR ICARUSGYM ENVIRONMENT ==============================
TTLSIM_CONFIG_PATH = 'config_fig_5_mu.py'   # Config file name for icarus-sim
ICARUS_OUTPUT = 'result.pickle'             # Icarus simulation output
TTL_MAX = np.inf                            # Maximum TTL values
CONTENT_MAX = N_CONTENTS                    # Maximum content ID (1-based: 1 to N_CONTENTS)
CACHE_SIZE_MAX = int(N_CONTENTS * CACHE_RATIO)  # Maximum cache size (rounded to integer)
# =================================================================================================

# ============================== CONSTANTS FOR AGENT ==============================
TIMESTEPS_PER_ITERATION = WORKLOAD_N_MEASURED   # Number of timesteps per iteration
CALLBACKS = Experiment0Callbacks                # Callbacks class for logging custom performance metrics
# Only count stats from this episode onward (discard early episodes for convergence).
EPISODE_MEASUREMENT_BEGIN = 400                  # Episode 400~500 구간만 hit_probs 집계
RESULT_OUTPUT_FILE_NAME = 'results_dehghan_prop_fair_fig_5_mu'  # Result output file name of callbacks

# ALG_TYPE: 'primal' | 'dual' | 'primal-dual'
# - dual: target h = u'^(-1)(alpha*s), TTL = -log(1-h)/λ 한 번에 설정. 이론식에 의존.
# - primal-dual: hit이면 TTL 감소, miss면 증가 (관측 hit/miss로 TTL 조정). 환경이 이론과 달라도 적응 가능.
# 수치해와 차이 남을 때 primal-dual 시도 권장 (환경 피드백 반영).
ALG_TYPE = 'primal-dual'

UTILITY_TYPE = 'beta-fairness'  # Type of utility function

# Input value of utility function: 'hit-probability' and 'hit-rate'. Default is 'hit-probability'
UTILITY_INPUT = 'hit-probability'

UTILITY_BETA = 1.       # Beta parameter for beta-fairness utility function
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
# 배치당 alpha 1회만 업데이트 (에피소드당 1회). per-observation이면 20만 번 중복되어 alpha 폭발.
# 1e-3 ~ 1e-2 정도가 수렴에 적당 (너무 크면 진동).
LR_GAMMA = 1e-3    # Update rate for Lagrange multiplier, per batch (See Section VII in the ref. 1)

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
ARRIVAL_STATS_TYPE = 'inter-arrival-time'

# Type of estimation: 'moving-average', 'total-average', and 'unbiased-sampling'. 'unbiased-sampling' means that
# inter-arrival time is estimated by unbiased sampling of remaining TTL in cache as described in Section VII-D in
# ref. 1. Note that 'unbiased-sampling' is effective only for 'inter-arrival-time' statistics type
ARRIVAL_STATS_ESTIMATE_TYPE = 'total-average'

ARRIVAL_STATS_LR = 0.01     # Update rate for arrival estimate. Effective for 'moving-average' estimate type
ARRIVAL_STATS_Z = 0.8       # Skewness parameter. Effective only for 'zipf' statistics type
# =================================================================================

# ============================== GENERAL SETTINGS FOR ICARUSGYM ACTUAL ENVIRONMENT ==============================
LOG_LEVEL = 'INFO'  # Output level of logging package

# Indicates whether simulation is run in parallel, or not (It should be 'False' for IcarusGym)
PARALLEL_EXECUTION = False

RESULTS_FORMAT = 'PICKLE'               # Format of output file
N_REPLICATIONS = 1                      # Number of replicated run of each simulation scenario
CACHING_GRANULARITY = 'OBJECT'
DATA_COLLECTORS = ['CACHE_HIT_RATIO']   # Specifies data collectors active in simulation
# ===============================================================================================================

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

experiment['strategy']['name'] = 'ICARUSGYM_LCE'            # Specifies cache strategy
experiment['strategy']['tau'] = TAU                         # Tau parameter of self-act LCE strategy
experiment['strategy']['default_weight'] = DEFAULT_WEIGHT   # Default weight of contents
experiment['strategy']['default_size'] = DEFAULT_SIZE       # Default size of contents
experiment['strategy']['content_max'] = CONTENT_MAX         # add by labry
experiment['cache_policy']['name'] = 'ICARUSGYM_TTL'        # Specifies cache policy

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
