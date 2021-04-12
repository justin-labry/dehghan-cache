# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

import numpy as np

from collections import deque
from experiments.experiment6.experiment6_callbacks import Experiment6Callbacks
from icarus.util import Tree


# ============================== CONSTANTS FOR MAIN ROUTINE ==============================
NUM_EPISODES = 1    # Number of episodes to evaluate
# ========================================================================================

# ============================== CONSTANTS FOR ICARUSGYM ACTUAL ENVIRONMENT ==============================
N_CONTENTS = 100        # Number of contents
WORKLOAD_N_WARM_UP = 0  # Number of sessions during warm-up period of simulation

# Number of sessions after warm-up period of simulation
NUM_REPEATS = 25
WORKLOAD_N_MEASURED = 1.5 * 60. * 30. * NUM_REPEATS * 2.
WORKLOAD_NAME = 'GROUP-NON-STATIONARY'  # Workload name
WORKLOAD_TIMES = list(np.arange(0., 1800. * NUM_REPEATS * 2., 1800.))
CG_WEIGHTS = [[1., 1.], [1., 1]]
CG_ALPHAS = [[0.8, 0.8], [0.8, 0.8]]
CG_RATES = [[0.1, 0.9], [1.8, 0.2]]
CG_NUM = int(len(CG_WEIGHTS[0]))
CG_SIZE = int(N_CONTENTS / CG_NUM)

SUB_WORKLOAD_GROUPS = [str(i) for i in list(range(0, CG_NUM))]  # Names of sub-workload groups
SUB_WORKLOAD_CONTENTS = {}  # Dictionary of contents that belong to each sub-workload group
SUB_WORKLOAD_TIMES = {}     # Dictionary of times when the characteristics of each sub-workload group changes
SUB_WORKLOAD_WEIGHTS = {}   # Dictionary of content weights changing spec of each sub-workload group
SUB_WORKLOAD_ALPHAS = {}    # Dictionary of alpha parameters changing spec of each sub-workload group
SUB_WORKLOAD_BETAS = {}     # Dictionary of beta parameters changing spec of each sub-workload group
SUB_WORKLOAD_RATES = {}     # Dictionary of rate parameters changing spec of each sub-workload group
SUB_WORKLOAD_KS = {}        # Dictionary of k parameters changing spec of each sub-workload group

# Dictionary of arrival types of each sub-workload group: 'Poisson' and 'Weibull'
SUB_WORKLOAD_ARRIVAL_TYPES = {}

CG_WEIGHTS_TR = list(zip(*CG_WEIGHTS))
CG_ALPHAS_TR = list(zip(*CG_ALPHAS))
CG_RATES_TR = list(zip(*CG_RATES))
for i, g in enumerate(SUB_WORKLOAD_GROUPS):
    SUB_WORKLOAD_CONTENTS[g] = list(range(i * CG_SIZE + 1, (i + 1) * CG_SIZE + 1))
    SUB_WORKLOAD_TIMES[g] = WORKLOAD_TIMES
    SUB_WORKLOAD_WEIGHTS[g] = list(CG_WEIGHTS_TR[i]) * NUM_REPEATS
    SUB_WORKLOAD_ALPHAS[g] = list(CG_ALPHAS_TR[i]) * NUM_REPEATS
    SUB_WORKLOAD_BETAS[g] = [0., 0.] * NUM_REPEATS
    SUB_WORKLOAD_RATES[g] = list(CG_RATES_TR[i]) * NUM_REPEATS
    SUB_WORKLOAD_ARRIVAL_TYPES[g] = 'Weibull'
    SUB_WORKLOAD_KS[g] = [1., 1.] * NUM_REPEATS
CACHE_RATIO = 0.1   # Ratio of cache per number of contents

# Size of sliding time window within which the hit probabilities are computed
TAU = 1.

DEFAULT_WEIGHT = 1.     # Default weight of content
DEFAULT_SIZE = 1.       # Default size of content
IS_RESET = True         # Whether the cache policy is reset or non-reset
# ========================================================================================================

# ============================== CONSTANTS FOR ICARUSGYM ENVIRONMENT ==============================
TTLSIM_CONFIG_PATH = 'config_gns_beta1_ns.py'   # Config file name for icarus-sim
ICARUS_OUTPUT = 'result.pickle'                 # Icarus simulation output
TTL_MAX = np.inf                                # Maximum TTL values
CONTENT_MAX = N_CONTENTS                        # Maximum content ID
CACHE_SIZE_MAX = CONTENT_MAX * CACHE_RATIO      # Maximum cache size
# =================================================================================================

# ============================== CONSTANTS FOR AGENT ==============================
TIMESTEPS_PER_ITERATION = WORKLOAD_N_MEASURED   # Number of timesteps per iteration
CALLBACKS = Experiment6Callbacks                # Callbacks class for logging custom performance metrics

# Importance weight for cache cost in performance objective compared to utility
XI = 0.

PERF_MEASURE_INTERVAL = 60. * 2.    # Performance measurement interval

# Small instead-of-zero value used for avoiding divide-by-zero error
CALLBACKS_EPSILON = 1e-6

USE_INFLUXDB_LOG = False                                    # Whether to log experimental results to InfluxDB
INFLUXDB_HOST = 'localhost'                                 # Host address of InfluxDB
INFLUXDB_PORT = '8086'                                      # Port address of InfluxDB
INFLUXDB_USERNAME = 'default_user'                          # User name of InfluxDB
INFLUXDB_PWD = 'default_pwd'                                # Password of InfluxDB
INFLUXDB_DB = 'default_simu_result'                         # Database name for logging
INFLUXDB_VIRTUAL_SIMU_START_TIME = '2020/01/01-00:00:00'    # Virtual simulation start time
ALG_NAME = 'dehghan'                                        # Name of algorithm to be logged
RESULT_OUTPUT_FILE_NAME = 'results/gns_beta1_ns'            # Result output file name of callbacks
WS_GROUPS = None
OPTIMAL_OBJECTIVES = [-1.551335783180646, -3.102671566361293] * NUM_REPEATS
BASELINE_OBJECTIVES = [-13.815510557964279, -27.631021115928554] * NUM_REPEATS
ACC_STATS_RENEWAL_TIMES = list(np.arange(1800., 1800. * (NUM_REPEATS * 2 + 2), 1800.))
MOVING_AVG_OBJ_RATE = 0.1

# Type of gradient update algorithm: 'primal', 'dual', and 'primal-dual'. Default is 'primal-dual'
ALG_TYPE = 'dual'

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
LR_GAMMA = 0.001    # Update rate for Lagrange multiplier (See Section VII in the ref. 1)

# Type of weight preprocessing: 'none', 'lambda-as-w', and 'lambda-weighted'. 'none' means that weight is used as it is
# received from environment. 'lambda-as-w' means that arrival rate is used as weight instead of the one received from
# environment. 'lambda-weighted' means that weight is re-weighted by arrival rate. In short, w = lambda * w. Default is
# 'none'
W_PREPROCESS_TYPE = 'lambda-as-w'

EPSILON = 1e-6      # Small instead-of-zero value used for avoiding divide-by-zero error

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
ARRIVAL_STATS_ESTIMATE_TYPE = 'moving-average'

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

experiment['workload']['sub_workload_groups'] = SUB_WORKLOAD_GROUPS     # Names of sub-workload groups

# Parameters of sub-workload groups
for g in SUB_WORKLOAD_GROUPS:
    experiment['workload'][g]['contents'] = SUB_WORKLOAD_CONTENTS[g]
    experiment['workload'][g]['times'] = SUB_WORKLOAD_TIMES[g]
    experiment['workload'][g]['weights'] = SUB_WORKLOAD_WEIGHTS[g]
    experiment['workload'][g]['alphas'] = SUB_WORKLOAD_ALPHAS[g]
    experiment['workload'][g]['betas'] = SUB_WORKLOAD_BETAS[g]
    experiment['workload'][g]['rates'] = SUB_WORKLOAD_RATES[g]
    experiment['workload'][g]['arrival_type'] = SUB_WORKLOAD_ARRIVAL_TYPES[g]
    experiment['workload'][g]['ks'] = SUB_WORKLOAD_KS[g]

experiment['content_placement']['name'] = 'UNIFORM'     # Specifies content source deployment
experiment['cache_placement']['name'] = 'UNIFORM'       # Specifies cache placement

# Size of cache in each node. If experiment['workload']['n_contents'] == 100 and
# experiment['cache_placement']['network_cache'] == 0.05, the cache size of each node becomes 5
experiment['cache_placement']['network_cache'] = CACHE_RATIO

experiment['strategy']['name'] = 'DEHGHAN_LCE'              # Specifies cache strategy
experiment['strategy']['tau'] = TAU                         # Tau parameter of self-act LCE strategy
experiment['strategy']['default_weight'] = DEFAULT_WEIGHT   # Default weight of contents
experiment['strategy']['default_size'] = DEFAULT_SIZE       # Default size of contents
experiment['cache_policy']['name'] = 'DEHGHAN_TTL'          # Specifies cache policy

# Indicates TTL is reset when a content is hit. If it is True, the expiration time is extended for each cache hit
experiment['cache_policy']['is_reset'] = IS_RESET

experiment['cache_policy']['epsilon_b'] = 0.2   # Specifies marginal cache size ratio
experiment['desc'] = ('Line topology with a single router - ' + 'strategy: %s / cache policy: %s' %
                      (str(experiment['strategy']['name']), str(experiment['cache_policy']['name'])))
EXPERIMENT_QUEUE.append(experiment)
# ==================================================================================================================
