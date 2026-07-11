# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

from collections import deque
from experiments.experiment0.experiment0_callbacks import Experiment0Callbacks
from icarus.util import Tree


# ============================== CONSTANTS FOR MAIN ROUTINE ==============================
NUM_EPISODES = 10    # Number of episodes to evaluate
# ========================================================================================

# ============================== CONSTANTS FOR ICARUSGYM ACTUAL ENVIRONMENT ==============================
N_CONTENTS = 10000                      # Number of contents
WORKLOAD_N_WARM_UP = 0                  # Number of sessions during warm-up period of simulation
WORKLOAD_N_MEASURED = N_CONTENTS * 20   # Number of sessions after warm-up period of simulation
WORKLOAD_NAME = 'STATIONARY'            # Workload name
ALPHA = 0.8                             # Alpha parameter
BETA = 0.                               # Beta parameter
RATE = 1.                               # Rate parameter
CACHE_RATIO = 0.1                       # Ratio of cache per number of contents

# Size of sliding time window within which the hit probabilities are computed
TAU = 1.

DEFAULT_WEIGHT = 1.     # Default weight of content
DEFAULT_SIZE = 1.       # Default size of content
# ========================================================================================================

# ============================== CONSTANTS FOR ICARUSGYM ENVIRONMENT ==============================
TTLSIM_CONFIG_PATH = 'config_fig_5.py'  # Config file name for icarus-sim
ICARUS_OUTPUT = 'result.pickle'         # Icarus simulation output
CONTENT_MAX = N_CONTENTS-1                # Maximum content ID
# =================================================================================================

# ============================== CONSTANTS FOR AGENT ==============================
TIMESTEPS_PER_ITERATION = WORKLOAD_N_MEASURED   # Number of timesteps per iteration
CALLBACKS = Experiment0Callbacks                # Callbacks class for logging custom performance metrics
EPISODE_MEASUREMENT_BEGIN = 0                   # Episode number to begin performance measurement (0 = measure from first episode)
RESULT_OUTPUT_FILE_NAME = 'results_lru_fig_5'   # Result output file name of callbacks
UTILITY_TYPE = 'lru'                            # Type of utility function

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

experiment['workload']['rate'] = RATE                   # Workload generation rate
experiment['workload']['alpha'] = ALPHA                 # Alpha parameter of workload generator
experiment['content_placement']['name'] = 'UNIFORM'     # Specifies content source deployment
experiment['cache_placement']['name'] = 'UNIFORM'       # Specifies cache placement

# Size of cache in each node. If experiment['workload']['n_contents'] == 100 and
# experiment['cache_placement']['network_cache'] == 0.05, the cache size of each node becomes 5
experiment['cache_placement']['network_cache'] = CACHE_RATIO

experiment['strategy']['name'] = 'PASSIVE_ICARUSGYM_LCE'     # Specifies cache strategy for GymProxy
experiment['strategy']['tau'] = TAU                 # Tau parameter of self-act LCE strategy
experiment['strategy']['content_max'] = N_CONTENTS  # Maximum content ID for PassiveIcarusGymLce
experiment['cache_policy']['name'] = 'LRU'          # Specifies cache policy

experiment['desc'] = ('Line topology with a single router - ' + 'strategy: %s / cache policy: %s' %
                      (str(experiment['strategy']['name']), str(experiment['cache_policy']['name'])))

EXPERIMENT_QUEUE.append(experiment)
# ==================================================================================================================
