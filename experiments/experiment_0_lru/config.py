from collections import deque
from dehghan_cache.evaluation import MainExperimentCallbacks
from icarus.util import Tree


# ============================== CONSTANTS FOR AGENT AND ICARUS-SIM SETTINGS ==============================
EPISODES_PER_ITER = 1                   # Number of episodes for each training iteration
CALLBACKS = MainExperimentCallbacks     # Callbacks class for logging custom performance metrics
XI = 0.                                 # Importance weight for cache cost in performance objective compared to utility
PERF_MEASURE_INTERVAL = 100.            # Interval of performance measurements (seconds). Recommended >= 100
USE_INFLUXDB_LOG = False                # Whether to log experimental results to InfluxDB
UTILITY_TYPE = 'beta-fairness'          # Type of utility function
UTILITY_BETA = 2.                       # Beta parameter for beta-fairness utility function

# Type of cost for extra storage: 'linear', 'cubic', 'square', and 'exponential' ('exp'). Default is 'linear'
C_TYPE = 'linear'

C_COEFF = 0.01                          # Coefficient of cost function for extra storage
IS_LABMDA_AS_W = True                   # Whether lambda as w

# Update rate of lambda (content request rate). This is used only when config['is_lambda_as_w'] == True
LAMBDA_UPDATE_RATE = 0.1

TTLSIM_CONFIG_PATH = 'config.py'        # Config file name for icarus-sim
ICARUS_OUTPUT = 'result.pickle'         # Icarus simulation output

# NUM_PERF_MEASURE has two different meanings as:
# (1) Stationary case: the number of performance measurements in an episode
# (2) Non-stationary case: the number of repeats of a set of patterns in an episode
NUM_PERF_MEASURE = 50

WORKLOAD_N_WARM_UP = 0                  # Number of sessions during warm-up period of simulation

# Workload name
WORKLOAD_NAME = 'STATIONARY'            # For stationary workload
# WORKLOAD_NAME = 'NON-STATIONARY'        # For non-stationary workload

# ===== Effective for only stationary workload =====
WORKLOAD_RATE = 100.                    # Workload generation rate
WORKLOAD_ALPHA = 1.0                    # Alpha parameter of workload generator
# ==================================================

# ===== Effective for only non-stationary workload =====
DURATIONS = [PERF_MEASURE_INTERVAL * 2, PERF_MEASURE_INTERVAL * 2]  # Durations of workloads
RATES = [100., 50.]                     # Workload generation rates
ALPHAS = [1., 0.7]                      # Alpha parameters of workload generators
BETAS = [0., 0.]                        # Beta parameters of workload generators
# ======================================================

# ===== Effective for only non-stationary workload =====
WORKLOAD_TIMES = [0]                    # Beginning times of workloads. The first one should be 0.
WORKLOAD_ALPHAS = []                    # Alpha parameters of workloads
WORKLOAD_BETAS = []                     # Beta parameters of workloads
WORKLOAD_RATES = []                     # Arrival rates of workloads
n_measured = 0
t = 0.
for i in range(NUM_PERF_MEASURE):
    for j in range(len(DURATIONS)):
        WORKLOAD_TIMES.append(t + DURATIONS[j])
        t += DURATIONS[j]
        n_measured += RATES[j] * DURATIONS[j]
    WORKLOAD_ALPHAS.extend(ALPHAS)
    WORKLOAD_BETAS.extend(BETAS)
    WORKLOAD_RATES.extend(RATES)

# Define the last workload
WORKLOAD_ALPHAS.append(ALPHAS[0])
WORKLOAD_BETAS.append(BETAS[0])
WORKLOAD_RATES.append(RATES[0])
n_measured += RATES[0] * DURATIONS[0]
# ======================================================

# Number of sessions after warm-up period of simulation. The number should be at least (workload_rate * strategy_t)
WORKLOAD_N_MEASURED = WORKLOAD_RATE * PERF_MEASURE_INTERVAL * (NUM_PERF_MEASURE + 1)    # For stationary workload
# WORKLOAD_N_MEASURED = n_measured                                                        # For non-stationary workload

CONTENT_MAX = 1000                                  # Total number of contents
CACHE_SIZE_MIN = int(CONTENT_MAX / 4)               # Minimum cache size
CACHE_SIZE_MAX = int(CONTENT_MAX / 4)               # Maximum cache size
CACHE_RATIO = float(CACHE_SIZE_MIN / CONTENT_MAX)   # Ratio of cache per number of contents
# =========================================================================================================

# ============================== GENERAL SETTINGS ==============================
LOG_LEVEL = 'INFO'                      # Output level of logging package

# Indicates whether simulation is run in parallel, or not (It should be 'False' for IcarusGym)
PARALLEL_EXECUTION = False

RESULTS_FORMAT = 'PICKLE'               # Format of output file
N_REPLICATIONS = 1                      # Number of replicated run of each simulation scenario
CACHING_GRANULARITY = 'OBJECT'
DATA_COLLECTORS = ['CACHE_HIT_RATIO']   # Specifies data collectors active in simulation
# ==============================================================================

# ============================== EXPERIMENT SETTINGS ==============================
# Create experiment queue object (double ended queue)
EXPERIMENT_QUEUE = deque()

# Build experiment objects with respect to varying options
experiment = Tree()

experiment['topology']['name'] = 'PATH'                 # Specifies network topology
experiment['topology']['n'] = 3                         # Number of nodes
experiment['topology']['delay'] = 10.                   # Transmission delay of every link in topology
experiment['workload']['name'] = WORKLOAD_NAME          # Workload name
experiment['workload']['n_contents'] = CONTENT_MAX      # Number of contents

# Number of sessions during warm-up period of simulation. '0' means there is no warm-up period
experiment['workload']['n_warmup'] = WORKLOAD_N_WARM_UP

# Number of sessions after warm-up period of simulation. The number should be at least (workload_rate * strategy_t)
experiment['workload']['n_measured'] = WORKLOAD_N_MEASURED

if WORKLOAD_NAME == 'STATIONARY':
    experiment['workload']['rate'] = WORKLOAD_RATE      # Workload generation rate
    experiment['workload']['alpha'] = WORKLOAD_ALPHA    # Alpha parameter of workload generator
elif WORKLOAD_NAME == 'NON-STATIONARY':
    experiment['workload']['times'] = WORKLOAD_TIMES    # Beginning times of workloads. The first one should be 0.
    experiment['workload']['alphas'] = WORKLOAD_ALPHAS  # Alpha parameters of workloads
    experiment['workload']['betas'] = WORKLOAD_BETAS    # Beta parameters of workloads
    experiment['workload']['rates'] = WORKLOAD_RATES    # Arrival rates of workloads
else:
    raise ValueError('workload name is unknown: {}'.format(experiment['workload']['name']))

experiment['content_placement']['name'] = 'UNIFORM'     # Specifies content source deployment
experiment['cache_placement']['name'] = 'UNIFORM'       # Specifies cache placement
experiment['strategy']['name'] = 'SELF_ACT_LCE'         # Specifies cache strategy
experiment['strategy']['tau'] = PERF_MEASURE_INTERVAL   # Tau parameter of self-act LCE strategy
experiment['cache_policy']['name'] = 'LRU'              # Specifies cache policy

# Size of cache in each node. If experiment['workload']['n_contents'] == 100 and
# experiment['cache_placement']['network_cache'] == 0.05, the cache size of each node becomes 5
experiment['cache_placement']['network_cache'] = CACHE_RATIO

experiment['desc'] = ('Line topology with a single router - ' + 'strategy: %s / cache policy: %s' %
                      (str(experiment['strategy']['name']), str(experiment['cache_policy']['name'])))

EXPERIMENT_QUEUE.append(experiment)
# =================================================================================
