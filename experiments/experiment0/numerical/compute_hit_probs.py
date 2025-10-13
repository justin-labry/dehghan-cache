# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

import sys

# Add IcarusGym and project root to Python path
sys.path.insert(0, '/home/labry/git/IcarusGym')
sys.path.insert(0, '/home/labry/git/dehghan-cache')

import dehghan_cache.evaluation.numerical as numerical
import numpy as np


def compute_hit_probs(output_file_names, z, ns, bs, alg_type, utility_type, alphas, beta=1.):
    for i in range(0, len(ns)):
        n, b, alpha, output_file_name = ns[i], bs[i], alphas[i], output_file_names[i]
        ws = np.array([1. / (float(i) ** z) for i in range(1, n + 1)])
        ws = ws / np.sum(ws)
        ss = np.ones(shape=(n,), dtype=int)
        t_c = 1. / alpha
        hit_probs = numerical.compute_hit_probs(ws, ss, b, alg_type=alg_type, t_c=t_c)
        hit_probs_ = numerical.compute_hit_probs(ws, ss, b, alg_type='utility-driven', utility_type=utility_type,
                                                 alpha=alpha, beta=beta)
        is_ = range(1, n + 1)
        np.savez(output_file_name, is_=is_, hit_probs=hit_probs, hit_probs_utility=hit_probs_)


def compute_hit_probs_lru():
    output_file_names = ['results_numerical_lru_fig_5']
    z = 0.01
    ns = [100]
    bs = [10]
    alphas = [0.0006791265875868896]
    alg_type = 'lru'
    utility_type = 'lru'
    compute_hit_probs(output_file_names, z, ns, bs, alg_type, utility_type, alphas=alphas)


def compute_hit_probs_fifo():
    output_file_names = ['results_numerical_fifo_fig_5']
    z = 0.8
    ns = [10000]
    bs = [1000]
    alphas = [0.0006058208993482402]
    alg_type = 'fifo'
    utility_type = 'fifo'
    compute_hit_probs(output_file_names, z, ns, bs, alg_type, utility_type, alphas=alphas)


def compute_hit_probs_prop_fair():
    output_file_names = ['results_numerical_prop_fair_fig_5']
    z = 0.8
    ns = [10000]
    bs = [1000]
    alphas = [0.001000000000000029]
    # alphas = [0.0007758692853551643]
    alg_type = 'proportionally-fair'
    utility_type = 'beta-fairness'
    beta = 1.
    compute_hit_probs(output_file_names, z, ns, bs, alg_type, utility_type, alphas=alphas, beta=beta)


def compute_hit_probs_max_min_fair():
    output_file_names = ['results_numerical_max_min_fair_fig_5']
    z = 0.8
    ns = [10000]
    bs = [1000]
    alphas = [np.inf]
    alg_type = 'max-min-fair'
    utility_type = 'beta-fairness'
    beta = np.inf
    compute_hit_probs(output_file_names, z, ns, bs, alg_type, utility_type, alphas=alphas, beta=beta)


def main():
    compute_hit_probs_lru()
    compute_hit_probs_fifo()
    compute_hit_probs_prop_fair()
    compute_hit_probs_max_min_fair()


if __name__ == "__main__":
    main()
