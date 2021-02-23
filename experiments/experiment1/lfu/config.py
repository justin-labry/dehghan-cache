# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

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
WORKLOAD_NAME = 'NON-STATIONARY'        # Workload name
TIMES = [0., 10., 20.]                  # Times when the characteristics of workload changes
WEIGHTS = [1., 0.5, 2.]                 # Content weights changing spec of workload
ALPHAS = [1., 0.5, 2.]                  # Alpha parameters changing spec of workload
BETAS = [0., 0.5, 1.]                   # Beta parameters changing spec of workload
RATES = [0.5, 2., 1.]                   # Rate parameters changing spec of workload
ARRIVAL_TYPE = 'Weibull'                # Arrival types of each sub-workload group: 'Poisson' and 'Weibull'
KS = [1., 1., 1.]                       # The parameters of Weibull distribution
CACHE_RATIO = 0.1                       # Ratio of cache per number of contents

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
INFLUXDB_VIRTUAL_SIMU_START_TIME = '2020/01/01-00:00:00'    # Virtual simulation start time
ALG_NAME = 'lfu'                                            # Name of algorithm to be logged
UTILITY_TYPE = 'beta-fairness'                              # Type of utility function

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

experiment['workload']['times'] = TIMES         # Times when the characteristics of workload changes
experiment['workload']['weights'] = WEIGHTS     # Content weights changing spec of each sub-workload group
experiment['workload']['alphas'] = ALPHAS       # Alpha parameters changing spec of workload
experiment['workload']['betas'] = BETAS         # Beta parameters changing spec of each sub-workload group
experiment['workload']['rates'] = RATES         # Rate parameters changing spec of each sub-workload group

# Arrival types of each sub-workload group: 'Poisson' and 'Weibull'
experiment['workload']['arrival_type'] = ARRIVAL_TYPE

experiment['workload']['ks'] = KS                       # The parameters of Weibull distribution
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
