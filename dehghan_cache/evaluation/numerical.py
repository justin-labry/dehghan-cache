"""
Dehghan's utility maximization-based numerical evaluation functions for calculating hit probabilities and Lagrange
multipliers for given caching algorithm type, weights and sizes of contents. This is implemented based on following
reference:
M. Dehghan et al., "A utility optimization approach to network cache design," IEEE/ACM Trans. Netw., vol. 27, no. 3,
pp. 1013-1027, May 2019 (Earlier version of the paper is presented in IEEE INFOCOM 2016).
"""

# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

import dehghan_cache.utility_functions as uf
import logging
import math
import numpy as np

from scipy import optimize


logger = logging.getLogger(__name__)


def compute_alpha(ws: np.ndarray, ss: np.ndarray, b: int, alpha_0: float = 1., alpha_min: float = 0,
                  alpha_max: float = 1e9, utility_type: str = 'beta-fairness', epsilon: float = 1e-9,
                  beta: float = 0.) -> float:
    """Computes Lagrange multiplier alpha for given utility function type, weights and sizes of contents

    :param ws: Weights of contents
    :param ss: Sizes of contents
    :param b: Cache size
    :param alpha_0: Initial alpha for root finding method
    :param alpha_min: Min alpha for root finding method
    :param alpha_max: Max alpha for root finding method
    :param utility_type: Type of utility function: 'beta-fairness', 'fifo', and 'lru'. Default is 'beta-fairness'
    :param epsilon: Small instead-of-zero value for avoiding divide-by-zero error
    :param beta: Fairness parameter of utility function (See the beginning of Section V in the ref.)
    :return: Lagrange multiplier alpha for given input parameters
    """

    if not isinstance(ws, np.ndarray):
        raise TypeError('Parameter ws should be a numpy array of float numbers.')
    if not isinstance(ss, np.ndarray):
        raise TypeError('Parameter ss should be a numpy array of float numbers.')
    utility_type = utility_type.lower()
    if utility_type not in ['fifo', 'lru', 'beta-fairness']:
        logger.info('Utility function type is invalid. Setting default one: beta-fairness.')
        utility_type = 'beta-fairness'
    n = len(ws)
    if utility_type == 'lru':
        compute_u_prime_inverse = (lambda alpha: sum([ss[i] * uf.LruUtilityFunction.
                                                     compute_u_prime_inverse_(ws[i], ss[i], alpha * ss[i], epsilon)
                                                      for i in range(0, n)]) - b)
    elif utility_type == 'fifo':
        compute_u_prime_inverse = (lambda alpha: sum([ss[i] * uf.FifoUtilityFunction.
                                                     compute_u_prime_inverse_(ws[i], ss[i], alpha * ss[i], epsilon)
                                                      for i in range(0, n)]) - b)
    else:
        compute_u_prime_inverse = (lambda alpha: sum([ss[i] * uf.BetaFairnessUtilityFunction.
                                                     compute_u_prime_inverse_(ws[i], ss[i], alpha * ss[i], epsilon,
                                                                              beta, ws, ss, n, b, i)
                                                      for i in range(0, n)]) - b)
    if beta == np.inf:
        alpha_ = None
    else:
        # Solves f(alpha) = 0 through a root finding method
        result = optimize.root_scalar(compute_u_prime_inverse, bracket=[alpha_min, alpha_max], x0=alpha_0)
        alpha_ = result.root
    return alpha_


def compute_hit_probs(ws: np.ndarray, ss: np.ndarray, b: int, alg_type: str = 'utility-driven',
                      utility_type: str = 'beta-fairness', epsilon: float = 1e-9, t_c: float = 1., alpha: float = 1.,
                      beta: float = 0.) -> np.ndarray:
    """Computes hit probabilities for given caching algorithm type, weights and sizes of contents

    :param ws: Weights of contents
    :param ss: Sizes of contents
    :param b: Cache size
    :param alg_type: Type of caching algorithm: 'lfu', 'lru', 'fifo', 'proportionally-fair',
    'min-potential-delay', 'max-min-fair', and 'utility-driven'. Default is 'utility-driven'
    :param utility_type: Type of utility function: 'beta-fairness', 'fifo', and 'lru'. Default is 'beta-fairness'
    :param epsilon: Small instead-of-zero value for avoiding divide-by-zero error
    :param t_c: Characteristic time of cache (See Section I and VI in the ref.)
    :param alpha: Lagrange multiplier (See Section IV in the ref.)
    :param beta: Fairness parameter of utility function (See the beginning of Section V in the ref.)
    :return: np.ndarray object that has the hit probabilities for given contents specified by ws and ss
    """

    if not isinstance(ws, np.ndarray):
        raise TypeError('Parameter ws should be a numpy array of float numbers.')
    if not isinstance(ss, np.ndarray):
        raise TypeError('Parameter ss should be a numpy array of float numbers.')
    alg_type = alg_type.lower()
    utility_type = utility_type.lower()
    if alg_type not in ['lfu', 'lru', 'fifo', 'proportionally-fair', 'min-potential-delay', 'max-min-fair',
                        'utility-driven']:
        logger.info('Algorithm type is invalid. Setting default one: utility-driven.')
        alg_type = 'utility-driven'
    if utility_type not in ['fifo', 'lru', 'beta-fairness']:
        logger.info('Utility function type is invalid. Setting default one: beta-fairness.')
        utility_type = 'beta-fairness'
    n = len(ws)
    if alg_type == 'lfu':
        is_ordered = sorted(range(0, n), key=lambda i: ws[i] / ss[i], reverse=True)
        ss_ordered = list(map(lambda i: ss[i], is_ordered))
        hit_probs = [0.] * n
        sum_s = 0.
        for i_, s in zip(is_ordered, ss_ordered):
            if sum_s + s <= b:
                hit_probs[i_] = 1.
                sum_s += s
            elif sum_s < b:
                hit_probs[i_] = (b - sum_s) / s
            else:
                break
    elif alg_type == 'lru':
        hit_probs = list(map(lambda i: 1. - math.exp(-ws[i] * t_c + epsilon), range(0, n)))
    elif alg_type == 'fifo':
        hit_probs = list(map(lambda i: 1. - 1. / (1. + ws[i] * t_c), range(0, n)))
    elif alg_type == 'proportionally-fair':
        ws_sum = np.sum(ws)
        hit_probs = list(map(lambda i: min(1, ws[i] * float(b) / (ss[i] * ws_sum)), range(0, n)))
    elif alg_type == 'min-potential-delay':
        sqrt_ws = np.sqrt(ws)
        sqrt_ws_sum = np.sum(sqrt_ws)
        hit_probs = list(map(lambda i: (sqrt_ws[i] * float(b)) / (ss[i] * sqrt_ws_sum), range(0, n)))
    elif alg_type == 'max-min-fair':
        hit_probs = list(map(lambda i: min(1., float(b) / (ss[i] * n)), range(0, n)))
    else:
        if utility_type == 'lru':
            hit_probs = list(map(lambda i:
                                 uf.LruUtilityFunction.compute_u_prime_inverse_(ws[i], ss[i], alpha * ss[i], epsilon),
                                 range(0, n)))
        elif utility_type == 'fifo':
            hit_probs = list(map(lambda i:
                                 uf.FifoUtilityFunction.compute_u_prime_inverse_(ws[i], ss[i], alpha * ss[i], epsilon),
                                 range(0, n)))
        else:
            hit_probs = list(map(lambda i:
                                 uf.BetaFairnessUtilityFunction.
                                 compute_u_prime_inverse_(ws[i], ss[i], alpha * ss[i], epsilon, beta, ws, ss, n, b, i),
                                 range(0, n)))
    hit_probs = np.clip(np.array(hit_probs), 0., 1.)
    return hit_probs
