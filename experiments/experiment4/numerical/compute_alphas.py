# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

from dehghan_cache.evaluation.numerical import *


def main():
    n = 101
    # ws = np.array([0.] + [10.] * 50 + [1.] * 50)    # For config_s1_beta_0.py
    ws = np.array([0.] + [2.] * 50 + [9.] * 50)    # For config_s2.py
    ss = np.ones(shape=(n, ), dtype=np.float)
    ws = ws / np.sum(ws)
    b = 10
    alpha_0 = 1.
    alpha_min = 0.
    alpha_max = 1e3
    beta = 1.
    alpha = compute_alpha(ws, ss, b, alpha_0=alpha_0, alpha_min=alpha_min, alpha_max=alpha_max,
                          utility_type='beta-fairness', beta=beta)
    beta = 2.
    alpha_ = compute_alpha(ws, ss, b, alpha_0=alpha_0, alpha_min=alpha_min, alpha_max=alpha_max,
                           utility_type='beta-fairness', beta=beta)
    beta = 10.
    ws *= 1e-9 / 2.
    alpha__ = compute_alpha(ws, ss, b, alpha_0=alpha_0, alpha_min=alpha_min, alpha_max=alpha_max,
                            utility_type='beta-fairness', beta=beta)
    beta = np.inf
    alpha___ = compute_alpha(ws, ss, b, alpha_0=alpha_0, alpha_min=alpha_min, alpha_max=alpha_max,
                             utility_type='beta-fairness', beta=beta)
    print('Alphas for a number of utility functions')
    print('Proportionally fair: {}'.format(alpha))
    print('Min potential delay: {}'.format(alpha_))
    print('Approximate max-min fair: {}'.format(alpha__))
    print('Max-min fair: {}'.format(alpha___))


if __name__ == "__main__":
    main()
