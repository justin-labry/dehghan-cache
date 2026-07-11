# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

import numpy as np

from collections import deque
from experiments.experiment0.experiment0_callbacks import Experiment0Callbacks
from icarus.util import Tree


# ============================== CONSTANTS FOR MAIN ROUTINE ==============================
NUM_EPISODES = 2    # Number of episodes to evaluate
# ========================================================================================

# ============================== CONSTANTS FOR ICARUSGYM ACTUAL ENVIRONMENT ==============================
N_CONTENTS = 1000                       # Number of contents (smaller for dummy testing)
WORKLOAD_N_WARM_UP = 0                  # Number of sessions during warm-up period of simulation
WORKLOAD_N_MEASURED = N_CONTENTS * 5    # Number of sessions after warm-up period of simulation (smaller for dummy testing)
WORKLOAD_NAME = 'STATIONARY'            # Workload name
ALPHA = 0.8                             # Alpha parameter
BETA = 0.                               # Beta parameter
RATE = 1.                               # Rate parameter
CACHE_RATIO = 0.1                       # Ratio of cache per number of contents

# Size of sliding time window within which the hit probabilities are computed
TAU = 1.

DEFAULT_WEIGHT = 1.     # Default weight of content
DEFAULT_SIZE = 1.       # Default size of content
IS_RESET = True         # Whether the cache policy is reset or non-reset
# ========================================================================================================

# ============================== CONSTANTS FOR ICARUSGYM ACTUAL ENVIRONMENT ==============================
TTLSIM_CONFIG_PATH = 'config_dummy.py'  # Path to TTL simulation config file
ICARUS_OUTPUT = 'result.pickle'         # Path to output file for Icarus simulation results
TTL_MAX = np.inf                        # Maximum TTL value
CONTENT_MAX = N_CONTENTS                # Maximum content ID
CACHE_SIZE_MAX = N_CONTENTS * CACHE_RATIO  # Maximum cache size

# IcarusGym experiment queue setting
EXPERIMENT_QUEUE = [
    {
        'topology': 'LINE',
        'strategy': 'ICARUSGYM_LCE',
        'cache_policy': 'ICARUSGYM_TTL',
        'workload': {
            'name': WORKLOAD_NAME,
            'n_contents': N_CONTENTS,
            'n_warmup': WORKLOAD_N_WARM_UP,
            'n_measured': WORKLOAD_N_MEASURED,
            'alpha': ALPHA,
            'beta': BETA,
            'rate': RATE
        },
        'cache_ratio': CACHE_RATIO,
        'tau': TAU,
        'default_weight': DEFAULT_WEIGHT,
        'default_size': DEFAULT_SIZE
    }
]
# ========================================================================================================

# ============================== CONSTANTS FOR RLlib ALGORITHM ==============================
TIMESTEPS_PER_ITERATION = 1             # Number of timesteps per iteration
CALLBACKS = Experiment0Callbacks        # Callbacks class for logging custom performance metrics
EPISODE_MEASUREMENT_BEGIN = 0           # Episode number when measurement begins
RESULT_OUTPUT_FILE_NAME = 'result.pickle'  # Output file name for results
# ==========================================================================================

# ============================== CONSTANTS FOR DUMMY CACHE AGENT ==============================
ALG_TYPE = 'dummy'                      # Algorithm type: 'dummy' for dummy cache agent

# Type of utility function: 'beta-fairness', 'fifo', and 'lru'. Default is 'beta-fairness'
UTILITY_TYPE = 'beta-fairness'

UTILITY_INPUT = 'hit-probability'       # Input value of utility function: 'hit-probability' and 'hit-rate'
UTILITY_BETA = 1.                       # Fairness parameter of beta fairness utility function
UTILITY_W_NORM = 0.                     # Value for normalizing weights when calculating the inverse of derivative of utility function

N = N_CONTENTS                          # Number of contents
W_0 = 1.                                # Initial weight of each content
S_0 = 1.                                # Initial size of each content

# Type of cost for extra storage: 'linear', 'cubic', 'square', and 'exponential' ('exp'). Default is 'linear'
C_TYPE = 'linear'

C_COEFF = 0.01                          # Coefficient of cost function for extra storage

# Type of weight preprocessing: 'none', 'lambda-as-w', and 'lambda-weighted'. 'none' means that weight is used as it
# is received from environment. 'lambda-as-w' means that arrival rate is used as weight instead of the one received
# from environment. 'lambda-weighted' means that weight is re-weighted by arrival rate. In short, w = lambda * w.
# Default is 'none'
W_PREPROCESS_TYPE = 'none'

EPSILON = 1e-6                          # Small instead-of-zero value used for avoiding divide-by-zero error

# Type of arrival (lambda) statistics: 'inter-arrival-time', 'arrival-rate', and 'zipf'. 'inter-arrival-time' means
# that lambda is indirectly estimated by estimating the average of inter-arrival time. 'arrival-rate' means that
# lambda is directly estimated by dividing the number of arrivals by time. 'zipf' means that lambda follows Zipf
# distribution with 1 / i^{z} where i is content ID and z is skewness parameter. Default is 'inter-arrival-time'
ARRIVAL_STATS_TYPE = 'inter-arrival-time'

# Type of estimation: 'total-average', 'moving-average', and 'unbiased-sampling'. 'unbiased-sampling' means that
# inter-arrival time is estimated by unbiased sampling of remaining TTL in cache as described in Section VII-D
# in ref. Note that this parameter is effective only for 'inter-arrival-time' statistics type
ARRIVAL_STATS_ESTIMATE_TYPE = 'total-average'

ARRIVAL_STATS_LR = 0.01                 # Update rate for arrival estimate. Effective for 'moving-average' estimate type
ARRIVAL_STATS_Z = 0.8                   # Skewness parameter. Effective only for 'zipf' statistics type
# ===========================================================================================================
