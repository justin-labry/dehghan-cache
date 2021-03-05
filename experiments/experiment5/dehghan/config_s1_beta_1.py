import numpy as np

from collections import deque
# from evaluations.eval_2021_0204.experiment1_callbacks import Experiment1Callbacks
# from experiments.experiment0.experiment0_callbacks import Experiment0Callbacks
# from experiments.experiment1.experiment1_callbacks import Experiment1Callbacks
from experiments.experiment5.experiment5_callbacks import Experiment5Callbacks
from icarus.util import Tree


# ============================== CONSTANTS FOR MAIN ROUTINE ==============================
NUM_EPISODES = 20    # Number of episodes to evaluate
# ========================================================================================

# ============================== CONSTANTS FOR ICARUSGYM ACTUAL ENVIRONMENT ==============================
N_CONTENTS = 100        # Number of contents
WORKLOAD_N_WARM_UP = 0  # Number of sessions during warm-up period of simulation

# for non-stationary workload
WORKLOAD_NAME = 'GROUP-NON-STATIONARY'
WORKLOAD_DURATIONS = [5]

# The raw configuration of traffic
# The format of each configuration is as follows:
#     [[group_1 for duration 1, group_2 for duration 1, ...],
#      [group_1 for duration 2, group_2 for duration 2, ...],
#      ...]
CG_WEIGHTS = [[1., 1.]]  # the content group weights
CG_ALPHAS = [[0.8, 0.8]]  # The parameters of zipf distribution for content group popularity
CG_BETAS = [[0., 0.]]  # not used in Caching_Sceec
CG_RATES = [[2000., 200.]]  # arrival rates  for content groups
CG_ARRIVAL_KS = [[1., 1.]]  # the parameters of Weibull distribution for content groups

assert len(WORKLOAD_DURATIONS) == len(CG_WEIGHTS), 'The number of sub workloads should match.'

CG_WEIGHT_MAX = 1000.
CG_NUM = int(len(CG_WEIGHTS[0]))
CG_SIZE = int(N_CONTENTS/CG_NUM)

assert N_CONTENTS == CG_NUM * CG_SIZE, 'CONTENT_MAX should be equal to CG_NUM * CG_SIZE.'

# ------------------------------------------------------------------------------
# Set Up Sub-Workload Parameters
# Initialize the parameters
SUB_WORKLOAD_GROUPS = [str(i) for i in list(range(0, CG_NUM))]  # Names of sub-workload groups
SUB_WORKLOAD_CONTENTS = {}      # Dictionary of contents that belong to each sub-workload group
SUB_WORKLOAD_DURATIONS = {}     # Dictionary of durations when the characteristics of each sub-workload group changes
SUB_WORKLOAD_WEIGHTS = {}       # Dictionary of content weights changing spec of each sub-workload group
SUB_WORKLOAD_ALPHAS = {}        # Dictionary of alpha parameters changing spec of each sub-workload group
SUB_WORKLOAD_BETAS = {}         # Dictionary of beta parameters changing spec of each sub-workload group
SUB_WORKLOAD_RATES = {}         # Dictionary of rate parameters changing spec of each sub-workload group

# Dictionary of arrival types of each sub-workload group: 'Poisson' and 'Weibull'
SUB_WORKLOAD_ARRIVAL_TYPES = {}

SUB_WORKLOAD_LAMBDAS = {}   # Dictionary of lambda parameters changing spec of each sub-workload group
SUB_WORKLOAD_KS = {}        # Dictionary of k parameters changing spec of each sub-workload group

# Reconstruct the parameters such that each element has the parameters for each sub-workload.
CG_WEIGHTS_TR = list(zip(*CG_WEIGHTS))
CG_ALPHAS_TR = list(zip(*CG_ALPHAS))
CG_BETAS_TR = list(zip(*CG_BETAS))
CG_RATES_TR = list(zip(*CG_RATES))
CG_ARRIVAL_KS_TR = list(zip(*CG_ARRIVAL_KS))

for i, g in enumerate(SUB_WORKLOAD_GROUPS):
    SUB_WORKLOAD_CONTENTS[g] = list(range(i * CG_SIZE + 1, (i + 1) * CG_SIZE + 1))
    SUB_WORKLOAD_DURATIONS[g] = WORKLOAD_DURATIONS
    SUB_WORKLOAD_WEIGHTS[g] = list(CG_WEIGHTS_TR[i])
    SUB_WORKLOAD_ALPHAS[g] = list(CG_ALPHAS_TR[i])
    SUB_WORKLOAD_BETAS[g] = list(CG_BETAS_TR[i])
    SUB_WORKLOAD_RATES[g] = list(CG_RATES_TR[i])
    SUB_WORKLOAD_ARRIVAL_TYPES[g] = 'Weibull'
    SUB_WORKLOAD_KS[g] = list(CG_ARRIVAL_KS_TR[i])
# ------------------------------------------------------------------------------

# Episode_length has two different meanings as follows:
# Stationary case: the number of ttl and cache_size decisions in an episode
# Non-stationary case: the number of repeats of a set of patterns in an episode
EPISODE_LENGTH = 20

CACHE_RATIO = 0.1   # Ratio of cache per number of contents

# CACHE_SIZE_CONSTRAINT: the cache size used in the cache cost constraint
# The average cost of cache should be bounded by the cost of the given CACHE_SIZE_CONSTRAINT.
# None implies that there is no constraint for cache size.
CACHE_SIZE_CONSTRAINT = int(N_CONTENTS * CACHE_RATIO)

# Size of sliding time window within which the hit probabilities are computed
TAU = 1.

DEFAULT_WEIGHT = 1.     # Default weight of content
DEFAULT_SIZE = 1.       # Default size of content
IS_RESET = False         # Whether the cache policy is reset or non-reset
# ========================================================================================================

# ============================== CONSTANTS FOR ICARUSGYM ENVIRONMENT ==============================
TTLSIM_CONFIG_PATH = 'config_s1_beta_1.py'  # Config file name for icarus-sim
ICARUS_OUTPUT = 'result.pickle'             # Icarus simulation output
TTL_MAX = np.inf                            # Maximum TTL values
CONTENT_MAX = N_CONTENTS                    # Maximum content ID
CACHE_SIZE_MAX = CONTENT_MAX * CACHE_RATIO  # Maximum cache size
# =================================================================================================

# ============================== CONSTANTS FOR AGENT ==============================
# CALLBACKS = Experiment0Callbacks                            # Callbacks class for logging custom performance metrics
# CALLBACKS = Experiment1Callbacks                            # Callbacks class for logging custom performance metrics
CALLBACKS = Experiment5Callbacks                            # Callbacks class for logging custom performance metrics
EPISODE_MEASUREMENT_BEGIN = 0                               # Episode number to begin performance measurement
RESULT_OUTPUT_FILE_NAME = 'dehghan_config_s1_beta_1'        # Result output file name of callbacks

"""
# Importance weight for cache cost in performance objective compared to utility
XI = 0.

PERF_MEASURE_INTERVAL = 1.                                  # Performance measurement interval
USE_INFLUXDB_LOG = False                                    # Whether to log experimental results to InfluxDB
INFLUXDB_HOST = '129.254.190.47'                            # Host address of InfluxDB
INFLUXDB_PORT = '8086'                                      # Port address of InfluxDB
INFLUXDB_USERNAME = 'dfaastlc'                              # User name of InfluxDB
INFLUXDB_PWD = 'dfaastlcpw'                                 # Password of InfluxDB
INFLUXDB_DB = 'sceec_simu_result'                           # Database name for logging
INFLUXDB_VIRTUAL_SIMU_START_TIME = '2020/02/02-00:00:00'    # Virtual simulation start time
ALG_NAME = 'dehghan_dual'                                   # Name of algorithm to be logged
"""

# Type of gradient update algorithm: 'primal', 'dual', and 'primal-dual'. Default is 'primal-dual'
ALG_TYPE = 'dual'

UTILITY_TYPE = 'beta-fairness'  # Type of utility function

# Input value of utility function: 'hit-probability' and 'hit-rate'. Default is 'hit-probability'
UTILITY_INPUT = 'hit-probability'

UTILITY_BETA = 1.       # Beta parameter for beta-fairness utility function
UTILITY_W_NORM = 1.     # Weight normalization parameter for utility function
N = N_CONTENTS          # Number of contents
W_0 = DEFAULT_WEIGHT    # Initial weight of each content
S_0 = DEFAULT_SIZE      # Initial size of each content
B_0 = N * CACHE_RATIO   # Initial size of cache
T_0 = 1.                # Initial time-to-live (TTL) value for unseen content

# Type of cost for extra storage: 'linear', 'cubic', 'square', and 'exponential' ('exp'). Default is 'linear'
C_TYPE = 'linear'

C_COEFF = 0.01      # Coefficient of cost function for extra storage
LR_K = 0.001        # TTL update rate for each content
LR_GAMMA = 1e-3    # Update rate for Lagrange multiplier (See Section VII in the ref. 1)

# Type of weight preprocessing: 'none', 'lambda-as-w', and 'lambda-weighted'. 'none' means that weight is used as it is
# received from environment. 'lambda-as-w' means that arrival rate is used as weight instead of the one received from
# environment. 'lambda-weighted' means that weight is re-weighted by arrival rate. In short, w = lambda * w. Default is
# 'none'
W_PREPROCESS_TYPE = 'lambda-weighted'

EPSILON = 1e-6     # Small instead-of-zero value used for avoiding divide-by-zero error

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
# ARRIVAL_STATS_TYPE = 'inter-arrival-time'
ARRIVAL_STATS_TYPE = 'inter-arrival-time'

# Type of estimation: 'moving-average', 'total-average', and 'unbiased-sampling'. 'unbiased-sampling' means that
# inter-arrival time is estimated by unbiased sampling of remaining TTL in cache as described in Section VII-D in
# ref. 1. Note that 'unbiased sampling' is effective only for 'inter-arrival-time' statistics type
ARRIVAL_STATS_ESTIMATE_TYPE = 'total-average'

ARRIVAL_STATS_LR = 0.001    # Update rate for arrival estimate. Effective for 'moving-average' estimate type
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

# Number of sessions after warm-up period of simulation
# It is calculated from sub-workload rates, durations, and episode length.
workload_n_measured_per_cycle = 0
for i in range(len(WORKLOAD_DURATIONS)):
    for j, g in enumerate(SUB_WORKLOAD_GROUPS):
        workload_n_measured_per_cycle += SUB_WORKLOAD_RATES[g][i] * WORKLOAD_DURATIONS[i]
WORKLOAD_N_MEASURED = workload_n_measured_per_cycle * EPISODE_LENGTH
experiment['workload']['n_measured'] = WORKLOAD_N_MEASURED

experiment['workload']['sub_workload_groups'] = SUB_WORKLOAD_GROUPS  # Names of sub-workload groups

# ------------------------------------------------------------------------------------
# Construct sub-workload traffic parameters for the entire episode
ep_sub_workload_times = {}
ep_sub_workload_weights = {}
ep_sub_workload_alphas = {}
ep_sub_workload_betas = {}
ep_sub_workload_rates = {}
ep_sub_workload_arrival_types = {}
ep_sub_workload_ks = {}
for g in SUB_WORKLOAD_GROUPS:
    ep_sub_workload_times[g] = [0]
    ep_sub_workload_weights[g] = []
    ep_sub_workload_alphas[g] = []
    ep_sub_workload_betas[g] = []
    ep_sub_workload_rates[g] = []
    ep_sub_workload_ks[g] = []
    last_time = 0
    for i in range(EPISODE_LENGTH):
        for j in range(len(SUB_WORKLOAD_DURATIONS[g])):
            ep_sub_workload_times[g].append(last_time + SUB_WORKLOAD_DURATIONS[g][j])
            last_time = last_time + SUB_WORKLOAD_DURATIONS[g][j]
        ep_sub_workload_weights[g].extend(SUB_WORKLOAD_WEIGHTS[g])
        ep_sub_workload_alphas[g].extend(SUB_WORKLOAD_ALPHAS[g])
        ep_sub_workload_betas[g].extend(SUB_WORKLOAD_BETAS[g])
        ep_sub_workload_rates[g].extend(SUB_WORKLOAD_RATES[g])
        ep_sub_workload_ks[g].extend(SUB_WORKLOAD_KS[g])
    # define the last sub_workload
    ep_sub_workload_weights[g].append(SUB_WORKLOAD_WEIGHTS[g][0])
    ep_sub_workload_alphas[g].append(SUB_WORKLOAD_ALPHAS[g][0])
    ep_sub_workload_betas[g].append(SUB_WORKLOAD_BETAS[g][0])
    ep_sub_workload_rates[g].append(SUB_WORKLOAD_RATES[g][0])
    ep_sub_workload_ks[g].append(SUB_WORKLOAD_KS[g][0])

    # Parameters of sub-workload groups
    experiment['workload'][g]['contents'] = SUB_WORKLOAD_CONTENTS[g]
    experiment['workload'][g]['times'] = ep_sub_workload_times[g]
    experiment['workload'][g]['weights'] = ep_sub_workload_weights[g]
    experiment['workload'][g]['alphas'] = ep_sub_workload_alphas[g]
    experiment['workload'][g]['betas'] = ep_sub_workload_betas[g]
    experiment['workload'][g]['rates'] = ep_sub_workload_rates[g]
    experiment['workload'][g]['arrival_type'] = SUB_WORKLOAD_ARRIVAL_TYPES[g]
    experiment['workload'][g]['ks'] = ep_sub_workload_ks[g]
# ------------------------------------------------------------------------------------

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
