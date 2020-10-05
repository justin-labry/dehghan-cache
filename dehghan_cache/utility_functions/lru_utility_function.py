"""
Utility function to simulate LRU cache. This is implemented based on following reference:
M. Dehghan et al., "A utility optimization approach to network cache design," IEEE/ACM Trans. Netw., vol. 27, no. 3,
pp. 1013-1027, May 2019 (Earlier version of the paper is presented in IEEE INFOCOM 2016).
"""

# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

import math

from dehghan_cache.dehghan_cache_policy import DehghanCachePolicy
from dehghan_cache.random_cache_policy import RandomCachePolicy
from dehghan_cache.from_contribs.util import inheritdoc
from dehghan_cache.utility_functions.base_utility_function import BaseUtilityFunction
from scipy import integrate
from typing import Union


class LruUtilityFunction(BaseUtilityFunction):
    """Class that represents a utility function to simulate LRU cache (See Section VI in the ref.). This utility
    function type should be used with reset TTL cache
    """

    def __init__(self, policy: Union[DehghanCachePolicy, RandomCachePolicy], epsilon: float):
        """Constructor of utility function to simulate LRU cache

        :param policy: Policy object that uses this utility function object
        :param epsilon: Small instead-of-zero value used for avoiding divide-by-zero error
        """

        super().__init__(policy)
        self._epsilon = epsilon

    @inheritdoc(BaseUtilityFunction)
    def compute_u(self, i: int, h: float) -> float:
        w = self._policy.w(i)
        s = self._policy.s(i)
        return w * s * self.li(1. - h)

    @inheritdoc(BaseUtilityFunction)
    def compute_u_prime(self, i: int, h: float) -> float:
        w = self._policy.w(i)
        s = self._policy.s(i)
        return (-1.) * w * s / math.log(max(1. - h, self._epsilon))

    @inheritdoc(BaseUtilityFunction)
    def compute_u_prime_inverse(self, i: int, alpha: float) -> float:
        w = self._policy.w(i)
        return 1. - math.exp((-1.) * w / alpha)

    @staticmethod
    def li(x):
        return integrate.quad(lambda t: 1. / math.log(t), 0, x)
