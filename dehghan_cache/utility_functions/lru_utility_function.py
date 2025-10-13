"""
Utility function to simulate LRU cache. This is implemented based on following reference:
M. Dehghan et al., "A utility optimization approach to network cache design," IEEE/ACM Trans. Netw., vol. 27, no. 3,
pp. 1013-1027, May 2019 (Earlier version of the paper is presented in IEEE INFOCOM 2016).
"""

# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

import math

from dehghan_cache.dehghan_cache_policy import DehghanCachePolicy
from dehghan_cache.dummy_cache_policy import DummyCachePolicy
from dehghan_cache.from_contribs.util import inheritdoc
from dehghan_cache.utility_functions.base_utility_function import BaseUtilityFunction
from scipy import integrate
from typing import Union


class LruUtilityFunction(BaseUtilityFunction):
    """Class that represents a utility function to simulate LRU cache (See Section VI in the ref.). This utility
    function type should be used with reset TTL cache
    """

    def __init__(self, policy: Union[DehghanCachePolicy, DummyCachePolicy], epsilon: float):
        """Constructor of utility function to simulate LRU cache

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
        return (-1.) * w * s / math.log(1. - x + self._epsilon)

    @inheritdoc(BaseUtilityFunction)
    def compute_u_prime_inverse(self, i: int, u_prime: float) -> float:
        w = self._policy.w(i)
        if self._policy.w_norm > 0:
            w = w / self._policy.w_sum * self._policy.w_norm
        s = self._policy.s(i)
        return self.compute_u_prime_inverse_(w, s, u_prime, self._epsilon)

    @staticmethod
    def li(x) -> float:
        """Compute logarithmic integral function in Section VI-B in the ref.

        :param x: Input parameter
        :return: Logarithmic integral function of x
        """

        # y, _, _, _, _ = integrate.quad(lambda t: 1. / math.log(t), 0, x)
        y, error = integrate.quad(lambda t: 1. / math.log(t), 0, x)
        return y

    @staticmethod
    def compute_u_(w: float, s: float, x: float, epsilon: float) -> float:
        """Computes utility function for given content weight w, size s, its performance value x and other parameters.
        The utility function is defined at the beginning of Section V in the ref.

        :param w: Weight of content
        :param s: Size of content
        :param x: Performance value related to content (hit probability)
        :param epsilon: Small instead-of-zero value for avoiding divide-by-zero error
        :return: Utility for given content weight and hit probability
        """

        # Clamp x to avoid singularities in li function
        # li(1-x) requires 1-x to be in (0, 1) to avoid log(1)=0 or log(0)=undefined
        x = max(epsilon, min(x, 1.0 - epsilon))
        return w * s * LruUtilityFunction.li(1. - x)

    @staticmethod
    def compute_u_prime_inverse_(w: float, s: float, u_prime: float, epsilon: float) -> float:
        """Computes inverse of derivative of utility function for given content weight w, size s, its performance value
        x and other parameters. The utility function is defined at the beginning of Section VI-B in the ref.

        :param w: Weight of content
        :param s: Size of content
        :param u_prime: Value of derivative of utility function
        :param epsilon: Small instead-of-zero value used for avoiding divide-by-zero error
        :return: Inverse of derivative of utility function for content i
        """

        u_prime = max(u_prime, epsilon)
        u_prime_inverse = 1. - math.exp((-1.) * w * s / u_prime)
        return u_prime_inverse
