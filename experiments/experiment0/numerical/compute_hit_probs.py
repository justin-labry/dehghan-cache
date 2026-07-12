# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

import sys
import os

# Add IcarusGym and project root to Python path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..', '..'))
sys.path.insert(0, '/home/labry/git/IcarusGym')
sys.path.insert(0, REPO_ROOT)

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
    """
    LRU 수치 해를 시뮬레이션 설정과 일관되게 계산한다.

    - workload Zipf 지수 z, n, b는 실험 설정(config_fig_5.py)과 맞춘다.
    - alpha는 z, n, b에 대해 매번 compute_alpha로 수치적으로 다시 구한다.
      (사전에 하드코딩된 값을 쓰지 않는다.)
    """
    output_file_names = ['results_numerical_lru_fig_5']

    # 실험 설정과 동일한 파라미터
    z = 0.8          # Zipf skewness (config_fig_5.py의 ALPHA와 일치)
    n = 10000
    b = 1000

    # Zipf 분포에 따른 가중치와 사이즈 벡터 구성
    ws = np.array([1. / (float(i) ** z) for i in range(1, n + 1)])
    ws = ws / np.sum(ws)
    ss = np.ones(shape=(n,), dtype=int)

    # 유틸리티 기반 LRU 문제에서 제약 ∑ s_i h_i = b 를 만족시키는 라그랑주 승수 alpha를
    # 수치적으로 다시 계산한다.
    alpha = numerical.compute_alpha(
        ws, ss, b,
        alpha_0=1.0,
        alpha_min=0.0,
        alpha_max=1e3,
        utility_type='lru',
    )

    ns = [n]
    bs = [b]
    alphas = [alpha]
    alg_type = 'lru'
    utility_type = 'lru'
    compute_hit_probs(output_file_names, z, ns, bs, alg_type, utility_type, alphas=alphas)


def compute_hit_probs_fifo():
    """
    FIFO 수치 해를 시뮬레이션 설정과 일관되게 계산한다.

    - workload Zipf 지수 z, n, b는 실험 설정(config_fig_5.py)과 맞춘다.
    - alpha는 z, n, b에 대해 매번 compute_alpha로 수치적으로 다시 구한다.
      (사전에 하드코딩된 값을 쓰지 않는다.)
    """
    output_file_names = ['results_numerical_fifo_fig_5']

    # 실험 설정과 동일한 파라미터
    z = 0.8          # Zipf skewness (config_fig_5.py의 ALPHA와 일치)
    n = 10000
    b = 1000

    # Zipf 분포에 따른 가중치와 사이즈 벡터 구성
    ws = np.array([1. / (float(i) ** z) for i in range(1, n + 1)])
    ws = ws / np.sum(ws)
    ss = np.ones(shape=(n,), dtype=int)

    # 유틸리티 기반 FIFO 문제에서 제약 ∑ s_i h_i = b 를 만족시키는 라그랑주 승수 alpha를
    # 수치적으로 다시 계산한다.
    alpha = numerical.compute_alpha(
        ws, ss, b,
        alpha_0=1.0,
        alpha_min=0.0,
        alpha_max=1e3,
        utility_type='fifo',
    )

    ns = [n]
    bs = [b]
    alphas = [alpha]
    alg_type = 'fifo'
    utility_type = 'fifo'
    compute_hit_probs(output_file_names, z, ns, bs, alg_type, utility_type, alphas=alphas)


def compute_hit_probs_prop_fair():
    """
    PF(Proportionally Fair) 수치 해를 시뮬레이션 설정과 일관되게 계산한다.

    - workload Zipf 지수 z, n, b는 실험 설정(config_fig_5_zipf.py)과 맞춘다.
    - alpha는 z, n, b에 대해 compute_alpha(utility_type='beta-fairness', beta=1)로 수치적으로 구한다.
      (사전에 하드코딩된 값을 쓰지 않는다.)
    """
    output_file_names = ['results_numerical_prop_fair_fig_5_zipf']

    # config_fig_5_zipf.py와 동일한 파라미터
    n = 10000                    # N_CONTENTS
    z = 0.8                      # ALPHA (workload Zipf skewness) / ARRIVAL_STATS_Z
    cache_ratio = 0.1            # CACHE_RATIO
    b = int(n * cache_ratio)     # CACHE_SIZE_MAX

    # Zipf 분포에 따른 가중치와 사이즈 벡터 구성
    ws = np.array([1. / (float(i) ** z) for i in range(1, n + 1)])
    ws = ws / np.sum(ws)
    ss = np.ones(shape=(n,), dtype=int)

    # PF(beta=1)에서 제약 ∑ s_i h_i = b 를 만족시키는 라그랑주 승수 alpha를 수치적으로 계산한다.
    alpha = numerical.compute_alpha(
        ws, ss, b,
        alpha_0=1.0,
        alpha_min=0.0,
        alpha_max=1e3,
        utility_type='beta-fairness',
        beta=1.0,
    )

    ns = [n]
    bs = [b]
    alphas = [alpha]
    alg_type = 'proportionally-fair'
    utility_type = 'beta-fairness'
    beta = 1.0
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
    # compute_hit_probs_max_min_fair()


if __name__ == "__main__":
    main()
