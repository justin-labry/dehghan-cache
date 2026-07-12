"""
Beta fairness utility function. This is implemented based on following reference:
M. Dehghan et al., "A utility optimization approach to network cache design," IEEE/ACM Trans. Netw., vol. 27, no. 3,
pp. 1013-1027, May 2019 (Earlier version of the paper is presented in IEEE INFOCOM 2016).
"""

# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

import logging
import math
import numpy as np

from dehghan_cache.dehghan_cache_policy import DehghanCachePolicy
from dehghan_cache.dummy_cache_policy import DummyCachePolicy
from dehghan_cache.from_contribs.util import inheritdoc
from dehghan_cache.utility_functions.base_utility_function import BaseUtilityFunction
from typing import Union


logger = logging.getLogger(__name__)


class BetaFairnessUtilityFunction(BaseUtilityFunction):
    """Class that represents beta fairness utility function (See Section V in the ref.)
    """

    def __init__(self, policy: Union[DehghanCachePolicy, DummyCachePolicy], epsilon: float, beta: float):
        """Constructor of beta fairness utility function object

        :param policy: Policy object that uses this utility function object
        :param epsilon: Small instead-of-zero value used for avoiding divide-by-zero error
        :param beta: Fairness parameter of utility function (See the beginning of Section V in the ref.)
        """

        super().__init__(policy)
        self._epsilon = epsilon
        self._beta = beta

    @inheritdoc(BaseUtilityFunction)
    def compute_u(self, i: int, x: float) -> float:
        w = self._policy.w(i)
        beta = self._beta
        return self.compute_u_(w, x, beta, self._epsilon)

    @inheritdoc(BaseUtilityFunction)
    def compute_u_prime(self, i: int, x: float) -> float:
        w = self._policy.w(i)
        beta = self._beta
        epsilon = self._epsilon
        return self.compute_u_prime_(w, x, beta, epsilon)

    @inheritdoc(BaseUtilityFunction)
    def compute_u_prime_inverse(self, i: int, u_prime: float, **kwargs) -> float:
        w = self._policy.w(i)
        if self._policy.w_norm > 0:
            w = w / self._policy.w_sum * self._policy.w_norm
        s = self._policy.s(i)
        return self.compute_u_prime_inverse_(w, s, u_prime, self._epsilon, self._beta, self._policy.ws, self._policy.ss,
                                             self._policy.n, self._policy.b_star, i)

    @staticmethod
    def compute_u_(w: float, x: float, beta: float, epsilon: float) -> float:
        """Computes utility function for given content weight w, its performance value x and other parameters. The
        utility function is defined at the beginning of Section V in the ref.

        :param w: Weight of content
        :param x: Performance value of content
        :param beta: Fairness parameter of utility function (See the beginning of Section V in the ref.)
        :param epsilon: Small instead-of-zero value for avoiding divide-by-zero error
        :return: Utility for given w, x, beta and epsilon
        """

        if beta == 0:
            return w * x
        elif beta == 1.:
            return w * math.log(x + epsilon)
        elif math.isinf(beta):
            # BUG-7: max-min fairness (beta -> inf). The beta>1 branch degenerates to
            # NaN here (epsilon**(beta-1) * (x+eps)**(1-beta) -> 0 * inf). The utility
            # value is undefined for max-min; return 0.0 defensively. The meaningful
            # max-min objective is min_i h_i, reported separately by the callback.
            logger.warning('compute_u_ called with beta=inf (max-min); utility value is '
                           'undefined -> returning 0.0. Use min_i h_i as the max-min metric.')
            return 0.0
        elif beta > 1:
            return w * epsilon ** (beta - 1.) * (x + epsilon) ** (1. - beta) / (1. - beta)
        else:
            return w * (x + epsilon) ** (1. - beta) / (1. - beta)

    @staticmethod
    def compute_u_prime_(w: float, x: float, beta: float, epsilon: float) -> float:
        """Computes derivative of utility function for given content weight w, its performance value x and other
        parameters. The utility function is defined at the beginning of Section V in the ref.

        :param w: Weight of content
        :param x: Performance value of content
        :param beta: Fairness parameter of utility function (See the beginning of Section V in the ref.)
        :param epsilon: Small instead-of-zero value for avoiding divide-by-zero error
        :return: Utility for given w, x, beta and epsilon
        """

        return w / (x + epsilon) ** beta

    @staticmethod
    def compute_u_prime_inverse_(w: float, s: float, u_prime: float, epsilon: float = 1e-6, beta: float = 1.0,
                                 ws: np.ndarray = None, ss: np.ndarray = None, n: int = None, b: int = None,
                                 i: int = None) -> float:
        """Computes inverse of derivative of utility function for given content weight w, size s, its performance value
        x and other parameters. The utility function is defined at the beginning of Section V in the ref.

        :param w: Weight of content
        :param s: Size of content
        :param u_prime: Value of derivative of utility function (See Section V in the ref.)
        :param epsilon: Small instead-of-zero value for avoiding divide-by-zero error
        :param beta: Fairness parameter of utility function (See the beginning of Section V in the ref.)
        :param ws: Weights of contents
        :param ss: Sizes of contents
        :param n: Number of contents
        :param b: Cache size
        :param i: Content ID
        :return: Inverse of derivative of utility function for content i
        """

        u_prime = max(u_prime, epsilon)
        b = float(b)
        if beta == 0:   # See Section V-A in the ref.
            us_prime_inverse = np.zeros(n)
            is_ordered = sorted(range(1, n), key=lambda i_: ws[i_] / ss[i_], reverse=True)
            ss_ordered = list(map(lambda i_: ss[i_], is_ordered))
            sum_s = 0.
            for i__, s in zip(is_ordered, ss_ordered):
                if sum_s + s <= b:
                    us_prime_inverse[i__] = 1.
                    sum_s += s
                elif sum_s < b:
                    us_prime_inverse[i__] = (b - sum_s) / s
                else:
                    break
            u_prime_inverse = us_prime_inverse[i]
        elif beta == np.inf:    # See Section V-D in the ref.
            u_prime_inverse = min(1., float(b) / (s * float(n - 1)))
        else:                   # Case of Section V-B and V-C in the ref.
            u_prime_inverse = w ** (1. / beta) / u_prime ** (1. / beta)
        return u_prime_inverse
