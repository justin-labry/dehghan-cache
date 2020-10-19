"""
Beta fairness utility function. This is implemented based on following reference:
M. Dehghan et al., "A utility optimization approach to network cache design," IEEE/ACM Trans. Netw., vol. 27, no. 3,
pp. 1013-1027, May 2019 (Earlier version of the paper is presented in IEEE INFOCOM 2016).
"""

# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

import math
import numpy as np

from dehghan_cache.dehghan_cache_policy import DehghanCachePolicy
from dehghan_cache.dummy_cache_policy import DummyCachePolicy
from dehghan_cache.from_contribs.util import inheritdoc
from dehghan_cache.utility_functions.base_utility_function import BaseUtilityFunction
from typing import Union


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
    def compute_u(self, i: int, h: float) -> float:
        w = self._policy.w(i)
        beta = self._beta

        if beta == 1.:
            return w * math.log(max(h, self._epsilon))
        else:
            return w * max(h, self._epsilon) ** (1. - beta) / (1. - beta)

    @inheritdoc(BaseUtilityFunction)
    def compute_u_prime(self, i: int, h: float) -> float:
        w = self._policy.w(i)
        beta = self._beta   # Fairness parameter of utility function (See the beginning of Section V in the ref.)
        if self._beta >= 0 and beta != 1:
            u_prime = w / max(h ** beta, self._epsilon)
        else:
            u_prime = w / max(h, self._epsilon)
        return u_prime

    @inheritdoc(BaseUtilityFunction)
    def compute_u_prime_inverse(self, i: int, alpha: float) -> float:
        n = self._policy.n
        w = self._policy.w(i)
        s = self._policy.s(i)
        b = self._policy.b      # Cache size
        beta = self._beta       # Fairness parameter of utility function (See the beginning of Section V in the ref.)
        if beta == 0:   # See Section V-A in the ref.
            us_prime_inverse = np.zeros(n)
            is_ordered = sorted(range(1, n), key=lambda i_: self._policy.w(i_) / self._policy.s(i_),
                                reverse=True)
            ss_ordered = list(map(lambda i_: self._policy.s(i_), is_ordered))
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
        elif beta == 1.:    # See Section V-B in the ref.
            u_prime_inverse = w / max(alpha * s, self._epsilon)
        elif beta == np.inf:    # See Section V-D in the ref.
            u_prime_inverse = b / (s * (n - 1))
        else:
            u_prime_inverse = w ** (1. / beta) / max((alpha * s) ** (1. / beta), self._epsilon)
        u_prime_inverse = min(1, u_prime_inverse)
        return u_prime_inverse
