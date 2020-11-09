"""
Utility function to simulate FIFO cache. This is implemented based on following reference:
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


class FifoUtilityFunction(BaseUtilityFunction):
    """Class that represents a utility function to simulate FIFO cache (See Section VI in the ref.). This utility
    function type should be used with non-reset TTL cache
    """

    def __init__(self, policy: Union[DehghanCachePolicy, DummyCachePolicy], epsilon: float):
        """Constructor of utility function to simulate FIFO cache

        :param policy: Policy object that uses this utility function object
        :param epsilon: Small instead-of-zero value used for avoiding divide-by-zero error
        """

        super().__init__(policy)
        self._epsilon = epsilon

    @inheritdoc(BaseUtilityFunction)
    def compute_u(self, i: int, h: float) -> float:
        w = self._policy.w(i)
        s = self._policy.s(i)
        return self.compute_u_(w, s, h, self._epsilon)

    @inheritdoc(BaseUtilityFunction)
    def compute_u_prime(self, i: int, h: float) -> float:
        w = self._policy.w(i)
        s = self._policy.s(i)
        return w * s * (1. / max(h, self._epsilon) - 1)

    @inheritdoc(BaseUtilityFunction)
    def compute_u_prime_inverse(self, i: int, alpha: float) -> float:
        return self.compute_u_prime_inverse_(self._policy.w(i), alpha, self._epsilon)

    @staticmethod
    def compute_u_(w: float, s: float, h: float, epsilon: float) -> float:
        """Computes utility function for given content weight and hit probability and other parameters. The utility
        function is defined at the beginning of Section V in the ref.

        :param w: Weight of content
        :param s: Size of content
        :param h: Hit probability of content
        :param epsilon: Small instead-of-zero value for avoiding divide-by-zero error
        :return: Utility for given content weight and hit probability
        """

        return w * s * (math.log(h + epsilon) - h)

    @staticmethod
    def compute_u_prime_inverse_(w: float, alpha: float, epsilon: float) -> float:
        """Computes inverse of derivative of utility function for given weight of content i and Lagrange multiplier.
        The utility function is defined at Section VI-A in the ref.

        :param w: Weight of content
        :param alpha: Lagrange multiplier (See Section IV in the ref.)
        :param epsilon: Small instead-of-zero value used for avoiding divide-by-zero error
        :return: Inverse of derivative of utility function for content i
        """

        alpha = max(alpha, epsilon)
        u_prime_inverse = 1. - 1. / (1. + w / alpha)
        return u_prime_inverse

