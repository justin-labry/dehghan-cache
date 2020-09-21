import copy

from collections import deque
from icarus.util import Tree


# ============================== GENERAL SETTINGS ==============================
LOG_LEVEL = 'INFO'              # Output level of logging package

# Indicates whether simulation is run in parallel, or not (It should be 'False' for IcarusGym)
PARALLEL_EXECUTION = False

RESULTS_FORMAT = 'PICKLE'       # Format of output file
N_REPLICATIONS = 1              # Number of replicated run of each simulation scenario
CACHING_GRANULARITY = 'OBJECT'

# Specifies data collectors active in simulation
DATA_COLLECTORS = ['CACHE_HIT_RATIO', 'LATENCY', 'LINK_LOAD', 'PATH_STRETCH']
# ==============================================================================

# ============================== Setting for simulation with Dehghan's agent ==============================
CONTENT_MAX = 16    # Total number of content
TTL_MIN = 1e-6      # Minimum ttl value
TTL_MAX = 100       # Maximum ttl value
CACHE_SIZE_MIN = 2  # Minimum cache size
CACHE_SIZE_MAX = CONTENT_MAX * 1.  # Maximum cache size
POPULARITY_MAX = 1000   # Maximum value of popularity
EPISODE_LENGTH = 100    # The number of ttl and cache_size decisions of an episode
# =========================================================================================================

# ============================== EXPERIMENT SETTINGS ==============================
# Create experiment queue object (double ended queue)
EXPERIMENT_QUEUE = deque()

# Build experiment objects with respect to varying options
experiment = Tree()

# Fixed settings
experiment['topology']['name'] = 'PATH'                 # Specifies network topology
experiment['topology']['n'] = 3                         # Number of nodes
experiment['topology']['delay'] = 10                    # Transmission delay of every link in topology
experiment['workload']['name'] = 'STATIONARY'           # Specifies workload generator
experiment['workload']['n_contents'] = CONTENT_MAX      # Number of contents

# Number of sessions during warm-up period of simulation. '0' means there is no warm-up period
experiment['workload']['n_warmup'] = 0
experiment['workload']['n_measured'] = 3000             # Number of sessions after warm-up period of simulation
experiment['workload']['rate'] = 1.                     # Workload generation rate
experiment['content_placement']['name'] = 'UNIFORM'     # Specifies content source deployment
experiment['cache_placement']['name'] = 'UNIFORM'       # Specifies cache placement
experiment['strategy']['name'] = 'DEHGHAN_LCE'          # Specifies cache strategy

# Specifies number of contents in observation object. '100' means that 100-most popular contents are only observed
experiment['cache_policy']['name'] = 'DEHGHAN_TTL'      # Specifies cache policy

# Indicates whether TTL is reset for each hit or not, in SCEEC TTL cache policy
experiment['cache_policy']['is_reset'] = False

# Varied settings
ALPHAS = [1.0]              # Alpha parameters of workload generator

# Size of cache in each node. If experiment['workload']['n_contents'] == 100 and
# experiment['cache_placement']['network_cache'] == 0.05, the cache size of each node becomes 5
NETWORK_CACHES = [0.05]

# Create experiments multiplexing all desired parameters
for alpha in ALPHAS:
    for network_cache in NETWORK_CACHES:
        experiment_ = copy.deepcopy(experiment)
        experiment_['workload']['alpha'] = alpha
        experiment_['cache_placement']['network_cache'] = network_cache
        experiment_['desc'] = ('Line topology with a single router - ' + 'Alpha: %s / network cache: %s' %
                               (str(alpha), str(network_cache)))
        EXPERIMENT_QUEUE.append(experiment_)
# =================================================================================
