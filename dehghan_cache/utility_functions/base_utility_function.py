from abc import *
from dehghan_cache.dehghan_cache_policy import DehghanCachePolicy


class BaseUtilityFunction(metaclass=ABCMeta):
    """Class that represents a utility function
    """

    def __init__(self, policy: DehghanCachePolicy):
        """Constructor of base utility function object

        :param policy: DehghanCachePolicy object that uses this utility function object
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
    def compute_u_prime(self, i: int) -> float:
        """Computes derivative of utility function for given content i. The utility function is defined at the
        beginning of Section V in the ref.

        :param i: Content i
        :return: Derivative of utility function for given content i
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
