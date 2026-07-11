# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>
# Max-min fair Zipf: 수치해(results_numerical_max_min_fair_fig_5.npz) vs Dehghan max-min 시뮬 (레이블 2개)
import os
import numpy as np
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..', '..'))
sys.path.insert(0, '/home/labry/git/IcarusGym')
sys.path.insert(0, REPO_ROOT)

from matplotlib import pyplot


def plot_results_max_min_fair_fig_5_zipf_numerical_vs_dehghan():
    """
    - Max-min fair (Numerical): results_numerical_max_min_fair_fig_5.npz 의 hit_probs
    - Max-min fair (Simulation): results_dehghan_max_min_fair_fig_5_zipf.npz 의 hit_probs
    """
    input_file_numerical = os.path.join(REPO_ROOT, 'results_numerical_max_min_fair_fig_5.npz')
    input_file_simulation = os.path.join(REPO_ROOT, 'results_dehghan_max_min_fair_fig_5_zipf.npz')
    output_file = os.path.join(REPO_ROOT, 'results_max_min_fair_fig_5_zipf_numerical_dehghan.png')
    labels = ['Max-min fair (Numerical)', 'Max-min fair (Simulation)']

    file_numerical = np.load(input_file_numerical)
    file_sim = np.load(input_file_simulation)
    hit_probs_num = np.array(file_numerical['hit_probs'], dtype=np.float64)
    hit_probs_sim = np.array(file_sim['hit_probs'], dtype=np.float64)

    n = len(hit_probs_sim)
    hit_probs_num = hit_probs_num[:n]
    xs = range(1, n + 1)

    hit_probs_num = np.maximum(hit_probs_num, 1e-10)
    hit_probs_sim = np.maximum(hit_probs_sim, 1e-10)

    pyplot.figure(0)
    # 시뮬레이션을 먼저 그린 뒤 Numerical을 그려서 빨간 곡선이 위(z-order)에 오도록 함
    line_sim, = pyplot.plot(xs, hit_probs_sim, color='blue')
    line_num, = pyplot.plot(xs, hit_probs_num, color='red')
    pyplot.legend([line_num, line_sim], labels)

    pyplot.xscale('log')
    pyplot.yscale('log')
    pyplot.ylim(1.25e-3, 1.20)
    pyplot.savefig(output_file)
    print(f"Plot saved to {output_file}")


if __name__ == "__main__":
    plot_results_max_min_fair_fig_5_zipf_numerical_vs_dehghan()
