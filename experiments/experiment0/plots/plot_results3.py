# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>
# PF Zipf(300/200): PF 수치해 vs Utility-driven PF 시뮬 (레이블 2개)
import os
import numpy as np
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..', '..'))
sys.path.insert(0, '/home/labry/git/IcarusGym')
sys.path.insert(0, REPO_ROOT)

from matplotlib import pyplot


def plot_results_prop_fair_fig_5_zipf_300_200():
    """
    - PF (Numerical): results_numerical_prop_fair_fig_5_zipf.npz 의 hit_probs
    - Utility-driven PF (Simulation): results_dehghan_prop_fair_fig_5_zipf_300_200.npz 의 hit_probs
    """
    input_file_numerical = os.path.join(REPO_ROOT, 'results_numerical_prop_fair_fig_5_zipf.npz')
    input_file_simulation = os.path.join(REPO_ROOT, 'results_dehghan_prop_fair_fig_5_zipf_300_200.npz')
    output_file = os.path.join(REPO_ROOT, 'results_prop_fair_fig_5_zipf_300_200.png')
    labels = ['PF (Numerical)', 'Utility-driven PF (Simulation)']

    file_numerical = np.load(input_file_numerical)
    file_sim = np.load(input_file_simulation)
    hit_probs_num = np.array(file_numerical['hit_probs'], dtype=np.float64)
    hit_probs_sim = np.array(file_sim['hit_probs'], dtype=np.float64)

    n = len(hit_probs_sim)
    hit_probs_num = hit_probs_num[:n]
    xs = range(1, n + 1)

    hit_probs_sim = np.maximum(hit_probs_sim, 1e-10)

    pyplot.figure(0)
    # 시뮬레이션을 먼저 그린 뒤 Numerical을 그려서 빨간 곡선이 위(z-order)에 오도록 함
    line_sim, = pyplot.plot(xs, hit_probs_sim, color='blue')
    line_num, = pyplot.plot(xs, hit_probs_num, color='red')
    pyplot.legend([line_num, line_sim], labels)

    pyplot.xscale('log')
    pyplot.yscale('log')
    # 로그 y축: 10^0보다 약간 위, 10^-3보다 살짝 위에서 시작해 10^-3 눈금/라벨이 안 나오게
    pyplot.ylim(1.25e-3, 1.20) # (1.25e-3, 1.12)
    pyplot.savefig(output_file)
    print(f"Plot saved to {output_file}")


if __name__ == "__main__":
    plot_results_prop_fair_fig_5_zipf_300_200()
