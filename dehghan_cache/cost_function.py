"""
Cost function and its derivative used for dehghan's caching algorithm. This is implemented based on following
reference:
M. Dehghan et al., "A utility optimization approach to network cache design," IEEE/ACM Trans. Netw., vol. 27, no. 3,
pp. 1013-1027, May 2019 (Earlier version of the paper is presented in IEEE INFOCOM 2016).
"""

# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

import math


def compute_c(c_type: str, c_coeff: float, x: float) -> float:
    """Computes cost for extra caching storage (See Section IV-B of the ref.). We defined four types of cost
    functions: Linear, square, cubic, and exponential

    :param c_type: Type of cost for extra storage: 'linear', 'cubic', 'square', and 'exponential' ('exp'). Default is
    'linear'
    :param c_coeff: Coefficient of cost function for extra storage
    :param x: Size of extra caching storage
    :return: Cost for extra caching storage usage x
    """

    x = max(0., x)
    if c_type == 'square':
        c = c_coeff * (x ** 2)
    elif c_type == 'cubic':
        c = c_coeff * (x ** 3)
    elif c_type == 'exponential' or c_type == 'exp':
        c = c_coeff * math.exp(x)
    else:
        c = c_coeff * x     # c_type == 'linear'
    return c


def compute_c_prime(c_type: str, c_coeff: float, x: float) -> float:
    """Computes derivative of cost for extra caching storage (See Section IV-B of the ref.). We defined four types
    of cost functions: Linear, square, cubic, and exponential

    :param c_type: Type of cost for extra storage: 'linear', 'cubic', 'square', and 'exponential' ('exp'). Default is
    'linear'
    :param c_coeff: Coefficient of cost function for extra storage
    :param x: Size of extra caching storage
    :return: Derivative of cost function for extra caching storage usage x
    """

    x = max(0., x)
    if c_type == 'square':
        c_prime = c_coeff * 2. * x
    elif c_type == 'cubic':
        c_prime = c_coeff * 3. * x ** 2.
    elif c_type == 'exponential' or c_type == 'exp':
        c_prime = c_coeff * math.exp(x)
    else:
        c_prime = c_coeff   # c_type == 'linear'
    return c_prime
