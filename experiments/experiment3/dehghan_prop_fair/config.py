import numpy as np

from collections import deque
from experiments.experiment3.experiment3_callbacks import Experiment3Callbacks
from icarus.util import Tree


# ============================== CONSTANTS FOR AGENT AND ICARUS-SIM SETTINGS ==============================
NUM_EPISODES = 10                   # Number of episodes to evaluate
TAU = 100.                          # Tau parameter of self-act LCE strategy (second)
CALLBACKS = Experiment3Callbacks    # Callbacks class for logging custom performance metrics
XI = 0.                             # Importance weight for cache cost in performance objective compared to utility
PERF_MEASURE_INTERVAL = 100.        # Interval of performance measurements (seconds). Recommended >= 100
ALGO_NAME = 'dehghan'               # Algorithm name parameter for callbacks
USE_INFLUXDB_LOG = False            # Whether to log experimental results to InfluxDB
INFLUXDB_HOST = '129.254.190.47'                    # Host address of InfluxDB
INFLUXDB_PORT = '8086'                              # Port address of InfluxDB
INFLUXDB_USERNAME = 'dfaastlc'                      # InfluxDB username
INFLUXDB_PASSWORD = 'dfaastlcpw'                    # InfluxDB password
INFLUXDB_DATABASE = 'dehghan_simu_result'           # InfluxDB database name
INFLUXDB_V_SIMU_START_TIME = '2020/01/01-00:00:00'  # InfluxDB virtual simulation start time
IS_RESET = True                                     # Whether the cache policy is reset or non-reset

# Type of gradient update algorithm: 'primal', 'dual', and 'primal-dual'. Default is 'primal-dual'
ALG_TYPE = 'dual'

UTILITY_TYPE = 'beta-fairness'  # Type of utility function
UTILITY_BETA = 1.               # Beta parameter for beta-fairness utility function
N = 1000                        # Total number of contents
T_DEFAULT = 1.                  # Default time-to-live (TTL) value for unseen content
TTL_MAX = np.inf                # Maximum TTL value

# Type of cost for extra storage: 'linear', 'cubic', 'square', and 'exponential' ('exp'). Default is 'linear'
C_TYPE = 'linear'

C_COEFF = 0.01              # Coefficient of cost function for extra storage
LR_K = 0.001                # TTL update rate for each content
LR_GAMMA = 10e-8            # Update rate for Lagrange multiplier (See Section VII in the ref.)
IS_LABMDA_AS_W = True       # Whether lambda as w

# Whether cache size is elastic or not. True means 'elastic', and False means 'fixed'. If cache size is elastic,
# agent control not only TTL values, but also cache size. If it is fixed, agent controls only TTL values
IS_ELASTIC_B = False

# Type of arrival rate (lambda) calculation: 'mu-estimate', 'lambda-estimate', and 'zipf'. 'mu-estimate' means that
# lambda is indirectly estimated by estimating the average of inter-arrival time. 'lambda-estimate' means that lambda is
# directly estimated by dividing the number of arrivals by time. 'zipf' means that lambda follows Zipf distribution with
# 1 / i^{z} where i is content ID and z is skewness parameter. Default is 'mu-estimate'
LAMBDA_CALC_TYPE = 'mu-estimate'

Z = 0.8                     # Skewness parameter. Effective only for 'zipf' calculation type

# Cache size update interval. 0 means that cache size is updated for each action. This setting is effective when
# is_elastic_b parameter is True
B_UPDATE_INTERVAL = 0.

TTLSIM_CONFIG_PATH = 'config.py'  # Config file name for icarus-sim
ICARUS_OUTPUT = 'result.pickle'                 # Icarus simulation output
WORKLOAD_RATE = 100.                            # Workload generation rate
WORKLOAD_ALPHA = 0.8                            # Alpha parameter of workload generator
WORKLOAD_N_WARM_UP = 0                          # Number of sessions during warm-up period of simulation
WORKLOAD_N_MEASURED = WORKLOAD_RATE * 200.      # Number of sessions after warm-up period of simulation
WORKLOAD_NAME = 'STATIONARY'                    # Workload name

CACHE_RATIO = 0.1                               # Ratio of cache per number of contents
# CACHE_RATIO = 0.5                               # Ratio of cache per number of contents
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
experiment['workload']['n_contents'] = N                # Number of contents

# Number of sessions during warm-up period of simulation. '0' means there is no warm-up period
experiment['workload']['n_warmup'] = WORKLOAD_N_WARM_UP

# Number of sessions after warm-up period of simulation. The number should be at least (workload_rate * strategy_t)
experiment['workload']['n_measured'] = WORKLOAD_N_MEASURED

experiment['workload']['rate'] = WORKLOAD_RATE                      # Workload generation rate
experiment['workload']['alpha'] = WORKLOAD_ALPHA                    # Alpha parameter of workload generator
experiment['content_placement']['name'] = 'UNIFORM'                 # Specifies content source deployment
experiment['cache_placement']['name'] = 'UNIFORM'                   # Specifies cache placement
experiment['strategy']['name'] = 'DEHGHAN_LCE'                      # Specifies cache strategy
experiment['strategy']['tau'] = TAU                                 # Tau parameter of self-act LCE strategy
experiment['cache_policy']['name'] = 'DEHGHAN_TTL'                  # Specifies cache policy

# Indicates TTL is reset when a content is hit. If it is True, the expiration time is extended for each cache hit
experiment['cache_policy']['is_reset'] = IS_RESET

experiment['cache_policy']['epsilon_b'] = 0.2   # Specifies marginal cache size ratio
# experiment['cache_policy']['epsilon_b'] = 0.    # Specifies marginal cache size ratio

# Size of cache in each node. If experiment['workload']['n_contents'] == 100 and
# experiment['cache_placement']['network_cache'] == 0.05, the cache size of each node becomes 5
experiment['cache_placement']['network_cache'] = CACHE_RATIO

experiment['desc'] = ('Line topology with a single router - ' + 'strategy: %s / cache policy: %s' %
                      (str(experiment['strategy']['name']), str(experiment['cache_policy']['name'])))

EXPERIMENT_QUEUE.append(experiment)
# =================================================================================
