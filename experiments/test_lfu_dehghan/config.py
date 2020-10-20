import numpy as np

from collections import deque
from dehghan_cache.evaluation import PerfTestCallbacks
from icarus.util import Tree


# ============================== CONSTANTS FOR AGENT AND ICARUS-SIM SETTINGS ==============================
EPISODES_PER_ITER = 1                           # Number of episodes for each training iteration
TAU = 1.                                        # Tau parameter of self-act LCE strategy (second)
CALLBACKS = PerfTestCallbacks                   # Callbacks class for logging custom performance metrics
HIT_PROB_UPDATE_RATE = 0.01                     # Hit probability update rate of callbacks
RESULT_OUTPUT_FILE_NAME = 'perf_test_results'   # Result output file name of callbacks
IS_RESET = False                                # Whether the cache policy is reset or non-reset

# Type of gradient update algorithm: 'primal', 'dual', and 'primal-dual'. Default is 'primal-dual'
ALG_TYPE = 'primal-dual'

UTILITY_TYPE = 'beta-fairness'                  # Type of utility function
UTILITY_BETA = 0.                               # Beta parameter for beta-fairness utility function
N = 100                                         # Number of contents
T_DEFAULT = 4.0                                 # Default time-to-live (TTL) value for unseen content
TTL_MAX = np.inf                                # Maximum TTL value

# Type of cost for extra storage: 'linear', 'cubic', 'square', and 'exponential' ('exp'). Default is 'linear'
C_TYPE = 'linear'

C_COEFF = 0.01                                  # Coefficient of cost function for extra storage
LR_K = 0.001                                    # TTL update rate for each content
LR_GAMMA = 0.001                                # Update rate for Lagrange multiplier (See Section VII in the ref.)
IS_LABMDA_AS_W = True                           # Whether lambda as w

# Whether cache size is elastic or not. True means 'elastic', and False means 'fixed'. If cache size is elastic,
# agent control not only TTL values, but also cache size. If it is fixed, agent controls only TTL values
IS_ELASTIC_B = False

# Cache size update interval. 0 means that cache size is updated for each action. This setting is effective when
# is_elastic_b parameter is True
B_UPDATE_INTERVAL = 0.

TTLSIM_CONFIG_PATH = 'config.py'                        # Config file name for icarus-sim
ICARUS_OUTPUT = 'result.pickle'                         # Icarus simulation output
WORKLOAD_N_WARM_UP = 0                                  # Number of sessions during warm-up period of simulation
WORKLOAD_NAME = 'STATIONARY'                            # For stationary workload
WORKLOAD_RATE = 10.                                     # Workload generation rate
WORKLOAD_ALPHA = 1.                                     # Alpha parameter of workload generator

# Number of sessions after warm-up period of simulation. The number should be at least (workload_rate * strategy_t)
WORKLOAD_N_MEASURED = 3000

CACHE_SIZE_MIN = int(N / 4)                             # Minimum cache size
CACHE_SIZE_MAX = int(N / 4)                             # Maximum cache size
CACHE_RATIO = float(CACHE_SIZE_MIN / N)                 # Ratio of cache per number of contents
# =========================================================================================================

# ============================== GENERAL SETTINGS ==============================
LOG_LEVEL = 'INFO'                                      # Output level of logging package

# Indicates whether simulation is run in parallel, or not (It should be 'False' for IcarusGym)
PARALLEL_EXECUTION = False

RESULTS_FORMAT = 'PICKLE'                               # Format of output file
N_REPLICATIONS = 1                                      # Number of replicated run of each simulation scenario
CACHING_GRANULARITY = 'OBJECT'
DATA_COLLECTORS = ['CACHE_HIT_RATIO']                   # Specifies data collectors active in simulation
# ==============================================================================

# ============================== EXPERIMENT SETTINGS ==============================
EXPERIMENT_QUEUE = deque()                                  # Create experiment queue object (double ended queue)
experiment = Tree()                                         # Build experiment objects with respect to varying options
experiment['topology']['name'] = 'PATH'                     # Specifies network topology
experiment['topology']['n'] = 3                             # Number of nodes
experiment['topology']['delay'] = 10.                       # Transmission delay of every link in topology
experiment['workload']['name'] = WORKLOAD_NAME              # Workload name
experiment['workload']['n_contents'] = N                    # Number of contents

# Number of sessions during warm-up period of simulation. '0' means there is no warm-up period
experiment['workload']['n_warmup'] = WORKLOAD_N_WARM_UP

experiment['workload']['n_measured'] = WORKLOAD_N_MEASURED  # Number of sessions after warm-up period of simulation

experiment['workload']['rate'] = WORKLOAD_RATE              # Workload generation rate
experiment['workload']['alpha'] = WORKLOAD_ALPHA            # Alpha parameter of workload generator
experiment['content_placement']['name'] = 'UNIFORM'         # Specifies content source deployment
experiment['cache_placement']['name'] = 'UNIFORM'           # Specifies cache placement
experiment['strategy']['name'] = 'DEHGHAN_LCE'              # Specifies cache strategy
experiment['strategy']['tau'] = TAU                         # Tau parameter of Dehghan LCE strategy
experiment['cache_policy']['name'] = 'DEHGHAN_TTL'          # Specifies cache policy

# Size of cache in each node. If experiment['workload']['n_contents'] == 100 and
# experiment['cache_placement']['network_cache'] == 0.05, the cache size of each node becomes 5
experiment['cache_placement']['network_cache'] = CACHE_RATIO

experiment['desc'] = ('Line topology with a single router - ' + 'strategy: %s / cache policy: %s' %
                      (str(experiment['strategy']['name']), str(experiment['cache_policy']['name'])))

EXPERIMENT_QUEUE.append(experiment)
# =================================================================================
