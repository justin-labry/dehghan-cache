# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>
# FIFO Zipf: 수치해(results_numerical_fifo_fig_5.npz) vs Dehghan FIFO 시뮬 (레이블 2개)
import os
import numpy as np
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..', '..'))
sys.path.insert(0, '/home/labry/git/IcarusGym')
sys.path.insert(0, REPO_ROOT)

from matplotlib import pyplot


def plot_results_fifo_fig_5_zipf_numerical_vs_dehghan():
    """
    - Utility-driven FIFO (Numerical): results_numerical_fifo_fig_5.npz 의 hit_probs_utility
      (Dehghan FIFO 시뮬과 동일한 유틸리티 최적화 해)
    - Utility-driven FIFO (Simulation): results_dehghan_fifo_fig_5_zipf.npz 의 hit_probs
    """
    input_file_numerical = os.path.join(REPO_ROOT, 'results_numerical_fifo_fig_5.npz')
    input_file_simulation = os.path.join(REPO_ROOT, 'results_dehghan_fifo_fig_5_zipf.npz')
    output_file = os.path.join(REPO_ROOT, 'results_fifo_fig_5_zipf_numerical_dehghan.png')
    labels = ['FIFO (Numerical)', 'Utility-driven FIFO (Simulation)']

    file_numerical = np.load(input_file_numerical)
    file_sim = np.load(input_file_simulation)
    hit_probs_num = np.array(file_numerical['hit_probs_utility'], dtype=np.float64)
    hit_probs_sim = np.array(file_sim['hit_probs'], dtype=np.float64)

    n = len(hit_probs_sim)
    hit_probs_num = hit_probs_num[:n]
    xs = range(1, n + 1)

    hit_probs_num = np.maximum(hit_probs_num, 1e-10)
    hit_probs_sim = np.maximum(hit_probs_sim, 1e-10)

    pyplot.figure(0)
    # 시뮬레이션을 먼저 그린 뒤 Numerical을 그려서 Numerical(빨간)이 위에 보이도록 함
    line_sim, = pyplot.plot(xs, hit_probs_sim, color='blue', zorder=1)
    line_num, = pyplot.plot(xs, hit_probs_num, color='red', zorder=10)
    pyplot.legend([line_num, line_sim], labels)
    # pyplot.legend([line_num], labels)

    pyplot.xscale('log')
    pyplot.yscale('log')
    pyplot.ylim(1.25e-3, 1.20)
    pyplot.savefig(output_file)
    print(f"Plot saved to {output_file}")


if __name__ == "__main__":
    plot_results_fifo_fig_5_zipf_numerical_vs_dehghan()
