# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

import dehghan_cache.evaluation.numerical as numerical
import numpy as np


def compute_hs_prop_fair_config_s1():
    n = 100
    ws = np.array([10.] * 50 + [1.] * 50)   # For config_s1.py
    ss = np.ones(shape=(n,), dtype=np.int)
    ws = ws / np.sum(ws)
    b = 10
    alpha = 0.09999999999970875
    beta = 1.
    hit_probs = numerical.compute_hit_probs(ws, ss, b, alg_type='utility-driven', utility_type='beta-fairness',
                                            alpha=alpha, beta=beta)
    is_ = range(1, n + 1)
    output_file_name = 'numerical_prop_fair_config_s1'
    np.savez(output_file_name, is_=is_, hit_probs=hit_probs)


def compute_hs_prop_fair_config_s2():
    n = 100
    ws = np.array([2.] * 50 + [9.] * 50)   # For config_s2.py
    ss = np.ones(shape=(n,), dtype=np.int)
    ws = ws / np.sum(ws)
    b = 10
    alpha = 0.09999999999970884
    beta = 1.
    hit_probs = numerical.compute_hit_probs(ws, ss, b, alg_type='utility-driven', utility_type='beta-fairness',
                                            alpha=alpha, beta=beta)
    is_ = range(1, n + 1)
    output_file_name = 'numerical_prop_fair_config_s2'
    np.savez(output_file_name, is_=is_, hit_probs=hit_probs)


def compute_hs_max_min_fair_config_s1():
    n = 100
    ws = np.array([10.] * 50 + [1.] * 50)   # For config_s1.py
    ss = np.ones(shape=(n,), dtype=np.int)
    ws = ws / np.sum(ws)
    b = 10
    alpha = 61426569.843004614
    beta = 10.
    hit_probs = numerical.compute_hit_probs(ws, ss, b, alg_type='utility-driven', utility_type='beta-fairness',
                                            alpha=alpha, beta=beta)
    is_ = range(1, n + 1)
    output_file_name = 'numerical_max_min_fair_config_s1'
    np.savez(output_file_name, is_=is_, hit_probs=hit_probs)


def compute_hs_max_min_fair_config_s2():
    n = 100
    ws = np.array([2.] * 50 + [9.] * 50)   # For config_s2.py
    ss = np.ones(shape=(n,), dtype=np.int)
    ws = ws / np.sum(ws)
    b = 10
    alpha = 79349287.51953195
    beta = 10.
    hit_probs = numerical.compute_hit_probs(ws, ss, b, alg_type='utility-driven', utility_type='beta-fairness',
                                            alpha=alpha, beta=beta)
    is_ = range(1, n + 1)
    output_file_name = 'numerical_max_min_fair_config_s2'
    np.savez(output_file_name, is_=is_, hit_probs=hit_probs)


def main():
    compute_hs_prop_fair_config_s1()
    compute_hs_prop_fair_config_s2()
    compute_hs_max_min_fair_config_s1()
    compute_hs_max_min_fair_config_s2()


if __name__ == "__main__":
    main()
