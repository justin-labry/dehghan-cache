# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

import sys
import os
# Add IcarusGym and project root to Python path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..', '..'))
sys.path.insert(0, '/home/labry/git/IcarusGym')
sys.path.insert(0, REPO_ROOT)

from dehghan_cache.evaluation.numerical import *


def main():
    z = 0.8
    n = 10000
    ws = np.array([1. / (float(i) ** z) for i in range(1, n + 1)])
    ws = ws / np.sum(ws)
    ss = np.ones(shape=(n, ), dtype=np.int32)
    b = 1000
    alpha_0 = 1.
    alpha_min = 0.
    alpha_max = 1e3
    alpha = compute_alpha(ws, ss, b, alpha_0=alpha_0, alpha_min=alpha_min, alpha_max=alpha_max, utility_type='lru')
    alpha_ = compute_alpha(ws, ss, b, alpha_0=alpha_0, alpha_min=alpha_min, alpha_max=alpha_max, utility_type='fifo')
    beta = 1.
    alpha__ = compute_alpha(ws, ss, b, alpha_0=alpha_0, alpha_min=alpha_min, alpha_max=alpha_max,
                            utility_type='beta-fairness', beta=beta)
    beta = 2.
    alpha___ = compute_alpha(ws, ss, b, alpha_0=alpha_0, alpha_min=alpha_min, alpha_max=alpha_max,
                             utility_type='beta-fairness', beta=beta)
    beta = np.inf
    alpha____ = compute_alpha(ws, ss, b, alpha_0=alpha_0, alpha_min=alpha_min, alpha_max=alpha_max,
                              utility_type='beta-fairness', beta=beta)
    print('Alphas for a number of utility functions')
    print('LRU: {}'.format(alpha))
    print('FIFO: {}'.format(alpha_))
    print('Proportionally fair: {}'.format(alpha__))
    print('Min potential delay: {}'.format(alpha___))
    print('Max-min fair: {}'.format(alpha____))


if __name__ == "__main__":
    main()
