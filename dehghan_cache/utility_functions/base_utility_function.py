"""
Utility function to make dehghan cache policy object simulate a number of cache policy. This is implemented based on
following reference:
M. Dehghan et al., "A utility optimization approach to network cache design," IEEE/ACM Trans. Netw., vol. 27, no. 3,
pp. 1013-1027, May 2019 (Earlier version of the paper is presented in IEEE INFOCOM 2016).
"""

# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

from abc import *
from dehghan_cache.dehghan_cache_policy import DehghanCachePolicy
from dehghan_cache.random_cache_policy import RandomCachePolicy
from typing import Union


class BaseUtilityFunction(metaclass=ABCMeta):
    """Class that represents a utility function
    """

    def __init__(self, policy: Union[DehghanCachePolicy, RandomCachePolicy]):
        """Constructor of base utility function object

        :param policy: Policy object that uses this utility function object
        """
        
        self._policy = policy

    @abstractmethod
    def compute_u(self, i: int, h: float) -> float:
        """Compute utility function of content i for given hit probability h

        :param i: Content ID
        :param h: Hit probability
        :return: Utility value of content i for hit probability h
        """

        raise NotImplementedError

    @abstractmethod
    def compute_u_prime(self, i: int, h: float) -> float:
        """Computes derivative of utility function for given content i and hit probability h. The utility function is
        defined at the beginning of Section V in the ref.

        :param i: Content ID
        :param h: Hit probability
        :return: Derivative of utility function for given content i and hit probability h
        """

        raise NotImplementedError

    @abstractmethod
    def compute_u_prime_inverse(self, i: int, alpha: float) -> float:
        """Computes inverse of derivative of utility function for given content i and Lagrange multiplier alpha.
        The utility function is defined at the beginning of Section V in the ref.

        :param i: Content ID
        :param alpha: Lagrange multiplier
        :return: Inverse of derivative of utility function for content i
        """

        raise NotImplementedError
