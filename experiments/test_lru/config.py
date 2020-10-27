from collections import deque
from dehghan_cache.evaluation import PerfTestCallbacks
from icarus.util import Tree


# ============================== CONSTANTS FOR AGENT AND ICARUS-SIM SETTINGS ==============================
NUM_EPISODES = 2                                # Number of episodes to evaluate
TAU = 1.                                        # Tau parameter of self-act LCE strategy (second)
CALLBACKS = PerfTestCallbacks                   # Callbacks class for logging custom performance metrics
EPISODE_MEASUREMENT_BEGIN = 1                   # Episode number to begin performance measurement
RESULT_OUTPUT_FILE_NAME = 'results_lru_n1e4'    # Result output file name of callbacks
UTILITY_TYPE = 'lru'                            # Type of utility function
UTILITY_BETA = 0.                               # Beta parameter for beta-fairness utility function
N = 10000                                       # Total number of contents
# N = 1000                                        # Total number of contents

# Type of cost for extra storage: 'linear', 'cubic', 'square', and 'exponential' ('exp'). Default is 'linear'
C_TYPE = 'linear'

C_COEFF = 0.01                                  # Coefficient of cost function for extra storage
IS_LABMDA_AS_W = True                           # Whether lambda as w

# Update rate of lambda (content request rate). This is used only when config['is_lambda_as_w'] == True
LAMBDA_UPDATE_RATE = 0.01

TTLSIM_CONFIG_PATH = 'config.py'                # Config file name for icarus-sim
ICARUS_OUTPUT = 'result.pickle'                 # Icarus simulation output
WORKLOAD_N_WARM_UP = 0                          # Number of sessions during warm-up period of simulation
WORKLOAD_N_MEASURED = N * 10                    # Number of sessions after warm-up period of simulation
WORKLOAD_NAME = 'STATIONARY'                    # Workload name
WORKLOAD_RATE = 1.                              # Workload generation rate
WORKLOAD_ALPHA = 0.8                            # Alpha parameter of workload generator
CACHE_RATIO = 0.1                               # Ratio of cache per number of contents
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

experiment['workload']['rate'] = WORKLOAD_RATE          # Workload generation rate
experiment['workload']['alpha'] = WORKLOAD_ALPHA        # Alpha parameter of workload generator
experiment['content_placement']['name'] = 'UNIFORM'     # Specifies content source deployment
experiment['cache_placement']['name'] = 'UNIFORM'       # Specifies cache placement
experiment['strategy']['name'] = 'SELF_ACT_LCE'         # Specifies cache strategy
experiment['strategy']['tau'] = TAU                     # Tau parameter of self-act LCE strategy
experiment['cache_policy']['name'] = 'LRU'              # Specifies cache policy

# Size of cache in each node. If experiment['workload']['n_contents'] == 100 and
# experiment['cache_placement']['network_cache'] == 0.05, the cache size of each node becomes 5
experiment['cache_placement']['network_cache'] = CACHE_RATIO

experiment['desc'] = ('Line topology with a single router - ' + 'strategy: %s / cache policy: %s' %
                      (str(experiment['strategy']['name']), str(experiment['cache_policy']['name'])))

EXPERIMENT_QUEUE.append(experiment)
# =================================================================================
