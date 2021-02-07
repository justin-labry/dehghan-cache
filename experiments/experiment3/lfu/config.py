from collections import deque
from experiments.experiment1.experiment1_callbacks import Experiment1Callbacks
from icarus.util import Tree


# ============================== CONSTANTS FOR MAIN ROUTINE ==============================
NUM_EPISODES = 1    # Number of episodes to evaluate
# ========================================================================================

# ============================== CONSTANTS FOR ICARUSGYM ACTUAL ENVIRONMENT ==============================
N_CONTENTS = 1000                       # Number of contents
WORKLOAD_N_WARM_UP = 0                  # Number of sessions during warm-up period of simulation
WORKLOAD_N_MEASURED = N_CONTENTS * 20   # Number of sessions after warm-up period of simulation

# For non-stationary workload
WORKLOAD_NAME = 'GROUP-NON-STATIONARY'
WORKLOAD_DURATIONS = [10, 10]

# The raw configuration of traffic
# The format of each configuration is as follows:
#     [[group_1 for duration 1, group_2 for duration 1, ...],
#      [group_1 for duration 2, group_2 for duration 2, ...],
#      ...]
CG_WEIGHTS = [[10., 1.], [2., 9.]]      # The content group weights
CG_ALPHAS = [[1., 0.8], [1., 0.8]]      # The parameters of zipf distribution for content group popularity
CG_BETAS = [[0., 0.], [0., 0.]]         # Not used in CachingSceec
CG_RATES = [[10., 0.1], [0.1, 10.]]     # Arrival rates  for content groups
CG_ARRIVAL_KS = [[1., 1.], [1., 1.]]    # The parameters of Weibull distribution for content groups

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
EPISODE_LENGTH = 50

CACHE_RATIO = 0.1   # Ratio of cache per number of contents

# Size of sliding time window within which the hit probabilities are computed
TAU = 1.

DEFAULT_WEIGHT = 1.     # Default weight of content
DEFAULT_SIZE = 1.       # Default size of content
IS_RESET = False        # Whether the cache policy is reset or non-reset
# ========================================================================================================

# ============================== CONSTANTS FOR ICARUSGYM ENVIRONMENT ==============================
TTLSIM_CONFIG_PATH = 'config.py'    # Config file name for icarus-sim
ICARUS_OUTPUT = 'result.pickle'     # Icarus simulation output
CONTENT_MAX = N_CONTENTS            # Maximum content ID
# =================================================================================================

# ============================== CONSTANTS FOR AGENT ==============================
TIMESTEPS_PER_ITERATION = WORKLOAD_N_MEASURED   # Number of timesteps per iteration
CALLBACKS = Experiment1Callbacks                # Callbacks class for logging custom performance metrics

# Importance weight for cache cost in performance objective compared to utility
XI = 5.

PERF_MEASURE_INTERVAL = 1.                                  # Performance measurement interval
USE_INFLUXDB_LOG = False                                    # Whether to log experimental results to InfluxDB
INFLUXDB_HOST = 'localhost'                                 # Host address of InfluxDB
INFLUXDB_PORT = '8086'                                      # Port address of InfluxDB
INFLUXDB_USERNAME = 'default_user'                          # User name of InfluxDB
INFLUXDB_PWD = 'default_pwd'                                # Password of InfluxDB
INFLUXDB_DB = 'default_simu_result'                         # Database name for logging
INFLUXDB_VIRTUAL_SIMU_START_TIME = '2020/01/01-00:00:00',   # Virtual simulation start time
ALG_NAME = 'dehghan'                                        # Name of algorithm to be logged
UTILITY_TYPE = 'fifo'                                       # Type of utility function

# Input value of utility function: 'hit-probability' and 'hit-rate'. Default is 'hit-probability'
UTILITY_INPUT = 'hit-probability'

UTILITY_BETA = 0.       # Beta parameter for beta-fairness utility function
N = N_CONTENTS          # Number of contents
W_0 = DEFAULT_WEIGHT    # Initial weight of each content
S_0 = DEFAULT_SIZE      # Initial size of each content

# Type of cost for extra storage: 'linear', 'cubic', 'square', and 'exponential' ('exp'). Default is 'linear'
C_TYPE = 'linear'

C_COEFF = 0.01  # Coefficient of cost function for extra storage

# Type of weight preprocessing: 'none', 'lambda-as-w', and 'lambda-weighted'. 'none' means that weight is used as it is
# received from environment. 'lambda-as-w' means that arrival rate is used as weight instead of the one received from
# environment. 'lambda-weighted' means that weight is re-weighted by arrival rate. In short, w = lambda * w. Default is
# 'none'
W_PREPROCESS_TYPE = 'lambda-as-w'

# Estimation type of arrival rate: 'moving-average' and 'total-average'
ARRIVAL_RATE_ESTIMATE_TYPE = 'total-average'

# Update rate for arrival rate estimate. Effective for 'moving-average' estimate type
LR_ARRIVAL_RATE = 0.01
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

# Number of sessions after warm-up period of simulation
# It is calculated from sub-workload rates, durations, and episode length.
workload_n_measured_per_cycle = 0
for i in range(len(WORKLOAD_DURATIONS)):
    for j, g in enumerate(SUB_WORKLOAD_GROUPS):
        workload_n_measured_per_cycle += SUB_WORKLOAD_RATES[g][i] * WORKLOAD_DURATIONS[i]
experiment['workload']['n_measured'] = workload_n_measured_per_cycle * EPISODE_LENGTH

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

experiment['strategy']['name'] = 'SELF_ACT_LCE'     # Specifies cache strategy
experiment['strategy']['tau'] = TAU                 # Tau parameter of self-act LCE strategy
experiment['cache_policy']['name'] = 'PERFECT_LFU'  # Specifies cache policy

experiment['desc'] = ('Line topology with a single router - ' + 'strategy: %s / cache policy: %s' %
                      (str(experiment['strategy']['name']), str(experiment['cache_policy']['name'])))

EXPERIMENT_QUEUE.append(experiment)
# ==================================================================================================================
