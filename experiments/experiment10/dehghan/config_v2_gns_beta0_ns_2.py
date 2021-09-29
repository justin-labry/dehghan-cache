# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

import numpy as np

from collections import deque
from experiments.util import make_repeated_workload_spec
from experiments.experiment10.experiment10_callbacks import Experiment10Callbacks
from icarus.util import Tree


# ============================== CONSTANTS FOR MAIN ROUTINE ==============================
NUM_EPISODES = 1    # Number of episodes to evaluate
# ========================================================================================

# ============================== CONSTANTS FOR ICARUSGYM ACTUAL ENVIRONMENT ==============================
EPISODE_LENGTH = 200  # the number of repeats of a set of patterns in an episode
N_CONTENTS = 100                        # Number of contents
WORKLOAD_N_WARM_UP = 0                  # Number of sessions during warm-up period of simulation
WORKLOAD_NAME = 'GROUP-NON-STATIONARY'  # Workload name
CG_NUM = 2
CG_SIZE = int(N_CONTENTS / CG_NUM)

WORKLOAD_DURATIONS = [60*100, 60*2, 60*18]

SUB_WORKLOAD_GROUPS = [str(i) for i in list(range(0, CG_NUM))]  # Names of sub-workload groups
SUB_WORKLOAD_SPECS = dict()
SUB_WORKLOAD_SPECS['0'] = {'contents': list(range(0 * CG_SIZE + 1, (0 + 1) * CG_SIZE + 1)),
                           'times': WORKLOAD_DURATIONS,
                           'weights': [5., 5., 5.],
                           'alphas': [0.8, 0.8, 0.8],
                           'betas': [0., 0., 0.],
                           'rates': [0.01, 0.01, 0.01],
                           'arrival_type': 'Weibull',
                           'ks': [1., 1., 1.],
                           'repeat': EPISODE_LENGTH}
SUB_WORKLOAD_SPECS['1'] = {'contents': list(range(1 * CG_SIZE + 1, (1 + 1) * CG_SIZE + 1)),
                           'times': WORKLOAD_DURATIONS,
                           'weights': [1., 1., 1.],
                           'alphas': [0.7, 0.7, 0.7],
                           'betas': [0., 0., 0.],
                           'rates': [1.0, 1.0, 1.0],
                           'arrival_type': 'Weibull',
                           'ks': [1., 1., 1.],
                           'repeat': EPISODE_LENGTH}

CACHE_RATIO = 0.05   # Ratio of cache per number of contents

# Size of sliding time window within which the hit probabilities are computed
TAU = 1.

DEFAULT_WEIGHT = 1.     # Default weight of content
DEFAULT_SIZE = 1.       # Default size of content
IS_RESET = True         # Whether the cache policy is reset or non-reset
# ========================================================================================================

# ============================== CONSTANTS FOR ICARUSGYM ENVIRONMENT ==============================
TTLSIM_CONFIG_PATH = 'config_v2_gns_beta0_ns_2.py'  # Config file name for icarus-sim
ICARUS_OUTPUT = 'result.pickle'                 # Icarus simulation output
TTL_MAX = np.inf                                # Maximum TTL values
CONTENT_MAX = N_CONTENTS                        # Maximum content ID
CACHE_SIZE_MAX = CONTENT_MAX                    # Maximum cache size
# =================================================================================================

# ============================== CONSTANTS FOR AGENT ==============================
CALLBACKS = Experiment10Callbacks               # Callbacks class for logging custom performance metrics

# Importance weight for cache cost in performance objective compared to utility
XI = 1.0

PERF_MEASURE_INTERVAL = 60. * 2.     # Performance measurement interval

# Small instead-of-zero value used for avoiding divide-by-zero error
CALLBACKS_EPSILON = 1e-6

USE_INFLUXDB_LOG = False                                    # Whether to log experimental results to InfluxDB
INFLUXDB_HOST = '129.254.190.47'                            # Host address of InfluxDB
INFLUXDB_PORT = '8086'                                      # Port address of InfluxDB
INFLUXDB_USERNAME = 'dfaastlc'                              # User name of InfluxDB
INFLUXDB_PWD = 'dfaastlcpw'                                 # Password of InfluxDB
INFLUXDB_DB = 'sceec_simu_result'                           # Database name for logging
INFLUXDB_VIRTUAL_SIMU_START_TIME = '2021/07/30-01:00:00'    # Virtual simulation start time
ALG_NAME = 'dehghan'                                        # Name of algorithm to be logged
RESULT_OUTPUT_FILE_NAME = 'tc-2021-0916-dehghan-beta0-ns-2'            # Result output file name of callbacks
WS_GROUPS = None
OPTIMAL_OBJECTIVES = [0.5650982507248026, 0.57044063618322, 5.065098250724802] * EPISODE_LENGTH
BASELINE_OBJECTIVES = [0., 0., 0.] * EPISODE_LENGTH
OPTIMAL_OBJ = 1.240
MOVING_AVG_OBJ_RATE = 0.2

# build the list of renewal times of acc_stats
renewal_times = []
prev = 0.
for i in range(EPISODE_LENGTH):
    for j in range(len(WORKLOAD_DURATIONS)):
        renewal_times.append(prev + WORKLOAD_DURATIONS[j])
        prev = renewal_times[-1]
renewal_times.append(np.inf)
ACC_STATS_RENEWAL_TIMES = renewal_times

# Type of gradient update algorithm: 'primal', 'dual', and 'primal-dual'. Default is 'primal-dual'
ALG_TYPE = 'primal'

UTILITY_TYPE = 'beta-fairness'  # Type of utility function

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
LR_K = 1000.          # TTL update rate for each content
LR_GAMMA = 0.001    # Update rate for Lagrange multiplier (See Section VII in the ref. 1)

# Type of weight preprocessing: 'none', 'lambda-as-w', and 'lambda-weighted'. 'none' means that weight is used as it is
# received from environment. 'lambda-as-w' means that arrival rate is used as weight instead of the one received from
# environment. 'lambda-weighted' means that weight is re-weighted by arrival rate. In short, w = lambda * w. Default is
# 'none'
W_PREPROCESS_TYPE = 'lambda-weighted'

EPSILON = 1e-6      # Small instead-of-zero value used for avoiding divide-by-zero error

# Whether cache size is elastic or not. True means 'elastic', and False means 'fixed'. If cache size is elastic,
# agent control not only TTL values, but also cache size. If it is fixed, agent controls only TTL values
IS_ELASTIC_B = True

# Cache size update interval. 0 means that cache size is updated for each action. This setting is effective when
# is_elastic_b parameter is True
B_UPDATE_INTERVAL = 60. * 20.

# Type of arrival (lambda) statistics: 'inter-arrival-time', 'arrival-rate', and 'zipf'. 'inter-arrival-time' means
# that lambda is indirectly estimated by estimating the average of inter-arrival time. 'arrival-rate' means that lambda
# is directly estimated by dividing the number of arrivals by time. 'zipf' means that lambda follows Zipf distribution
# with 1 / i^{z} where i is content ID and z is skewness parameter. Default is 'inter-arrival-time'
# ARRIVAL_STATS_TYPE = 'arrival-rate'
ARRIVAL_STATS_TYPE = 'inter-arrival-time'

# Type of estimation: 'moving-average', 'total-average', and 'unbiased-sampling'. 'unbiased-sampling' means that
# inter-arrival time is estimated by unbiased sampling of remaining TTL in cache as described in Section VII-D in
# ref. 1. Note that 'unbiased-sampling' is effective only for 'inter-arrival-time' statistics type
ARRIVAL_STATS_ESTIMATE_TYPE = 'moving-average'
# ARRIVAL_STATS_ESTIMATE_TYPE = 'total-average'

ARRIVAL_STATS_LR = 0.5    # Update rate for arrival estimate. Effective for 'moving-average' estimate type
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

experiment['workload']['sub_workload_groups'] = SUB_WORKLOAD_GROUPS     # Names of sub-workload groups

# Parameters of sub-workload groups
max_duration_sum = 0.
mean_rate_sum = 0.
for g in SUB_WORKLOAD_GROUPS:
    sub_workload_spec, duration_sum, arrival_sum = make_repeated_workload_spec(SUB_WORKLOAD_SPECS[g])
    experiment['workload'][g]['contents'] = sub_workload_spec['contents']
    experiment['workload'][g]['times'] = sub_workload_spec['times']
    experiment['workload'][g]['weights'] = sub_workload_spec['weights']
    experiment['workload'][g]['alphas'] = sub_workload_spec['alphas']
    experiment['workload'][g]['betas'] = sub_workload_spec['betas']
    experiment['workload'][g]['rates'] = sub_workload_spec['rates']
    experiment['workload'][g]['arrival_type'] = sub_workload_spec['arrival_type']
    experiment['workload'][g]['ks'] = sub_workload_spec['ks']
    mean_rate = arrival_sum / duration_sum
    max_duration_sum = max(max_duration_sum, duration_sum)
    mean_rate_sum += mean_rate

WORKLOAD_N_MEASURED = int(max_duration_sum * mean_rate_sum)
TIMESTEPS_PER_ITERATION = WORKLOAD_N_MEASURED               # Number of timesteps per iteration
experiment['workload']['n_measured'] = WORKLOAD_N_MEASURED  # Number of sessions after warm-up period of simulation
experiment['content_placement']['name'] = 'UNIFORM'         # Specifies content source deployment
experiment['cache_placement']['name'] = 'UNIFORM'           # Specifies cache placement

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
