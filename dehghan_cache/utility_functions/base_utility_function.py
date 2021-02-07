"""
Utility function to make dehghan cache policy object simulate a number of cache policy. This is implemented based on
following reference:
M. Dehghan et al., "A utility optimization approach to network cache design," IEEE/ACM Trans. Netw., vol. 27, no. 3,
pp. 1013-1027, May 2019 (Earlier version of the paper is presented in IEEE INFOCOM 2016).
"""

# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

from abc import *
from dehghan_cache.dehghan_cache_policy import DehghanCachePolicy
from dehghan_cache.dummy_cache_policy import DummyCachePolicy
from typing import Union


class BaseUtilityFunction(metaclass=ABCMeta):
    """Class that represents a utility function
    """

    def __init__(self, policy: Union[DehghanCachePolicy, DummyCachePolicy]):
        """Constructor of base utility function object

        :param policy: Policy object that uses this utility function object
        """
        
        self._policy = policy

    @abstractmethod
    def compute_u(self, i: int, x: float) -> float:
        """Compute utility function for given content i and its performance value x

        :param i: Content ID
        :param x: Performance value related to content
        :return: Utility value for given i and x
        """

        raise NotImplementedError

    @abstractmethod
    def compute_u_prime(self, i: int, x: float) -> float:
        """Computes derivative of utility function for given content i and its performance value x. The utility function
        is defined at the beginning of Section V in the ref.

        :param i: Content ID
        :param x: Performance value related to content
        :return: Derivative of utility function for given i and x
        """

        raise NotImplementedError

    @abstractmethod
    def compute_u_prime_inverse(self, i: int, u_prime: float) -> float:
        """Computes inverse of derivative of utility function for given content i and value of derivative of utility
        function u_prime. The utility function is defined at the beginning of Section V in the ref.

        :param i: Content ID
        :param u_prime: Value of derivative of utility function
        :return: Inverse of derivative of utility function for given w and u_prime
        """

        raise NotImplementedError
