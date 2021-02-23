"""
Utility function to simulate FIFO cache. This is implemented based on following reference:
M. Dehghan et al., "A utility optimization approach to network cache design," IEEE/ACM Trans. Netw., vol. 27, no. 3,
pp. 1013-1027, May 2019 (Earlier version of the paper is presented in IEEE INFOCOM 2016).
"""

# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

import math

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
    def compute_u(self, i: int, x: float) -> float:
        w = self._policy.w(i)
        s = self._policy.s(i)
        return self.compute_u_(w, s, x, self._epsilon)

    @inheritdoc(BaseUtilityFunction)
    def compute_u_prime(self, i: int, x: float) -> float:
        w = self._policy.w(i)
        s = self._policy.s(i)
        return w * s * (1. / max(x, self._epsilon) - 1)

    @inheritdoc(BaseUtilityFunction)
    def compute_u_prime_inverse(self, i: int, u_prime: float) -> float:
        w = self._policy.w(i)
        if self._policy.w_norm > 0:
            w = w / self._policy.w_sum * self._policy.w_norm
        s = self._policy.s(i)
        return self.compute_u_prime_inverse_(w, s, u_prime, self._epsilon)

    @staticmethod
    def compute_u_(w: float, s: float, x: float, epsilon: float) -> float:
        """Computes utility function for given content weight and hit probability and other parameters. The utility
        function is defined at the beginning of Section V in the ref.

        :param w: Weight of content
        :param s: Size of content
        :param x: Performance value related to content
        :param epsilon: Small instead-of-zero value for avoiding divide-by-zero error
        :return: Utility for given content weight and hit probability
        """

        return w * s * (math.log(x + epsilon) - x)

    @staticmethod
    def compute_u_prime_inverse_(w: float, s: float, u_prime: float, epsilon: float) -> float:
        """Computes inverse of derivative of utility function for given content weight w, size s, its performance value
        x and other parameters. The utility function is defined at the beginning of Section VI-A in the ref.

        :param w: Weight of content
        :param s: Size of content
        :param u_prime: Value of derivative of utility function
        :param epsilon: Small instead-of-zero value used for avoiding divide-by-zero error
        :return: Inverse of derivative of utility function for content i
        """

        u_prime = max(u_prime, epsilon)
        u_prime_inverse = 1. - 1. / (1. + w * s / u_prime)
        return u_prime_inverse

