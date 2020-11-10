# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

import logging
import numpy as np

from matplotlib import pyplot


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger('main')


def main():
    results_files = dict()
    results_files['Proportionally fair'] = [
        '/home/sjshin/programming/python/dehghan-cache/experiments/experiment2/dehghan_prop_fair/' +
        'results_dehghan_prop_fair_alpha_0_4.npz',
        '/home/sjshin/programming/python/dehghan-cache/experiments/experiment2/dehghan_prop_fair/' +
        'results_dehghan_prop_fair_alpha_0_6.npz',
        '/home/sjshin/programming/python/dehghan-cache/experiments/experiment2/dehghan_prop_fair/' +
        'results_dehghan_prop_fair_alpha_0_8.npz',
        '/home/sjshin/programming/python/dehghan-cache/experiments/experiment2/dehghan_prop_fair/' +
        'results_dehghan_prop_fair_alpha_1_0.npz',
        '/home/sjshin/programming/python/dehghan-cache/experiments/experiment2/dehghan_prop_fair/' +
        'results_dehghan_prop_fair_alpha_1_2.npz']
    results_files['Utility-driven LFU'] = [
        '/home/sjshin/programming/python/dehghan-cache/experiments/experiment2/dehghan_lfu/' +
        'results_dehghan_lfu_alpha_0_4.npz',
        '/home/sjshin/programming/python/dehghan-cache/experiments/experiment2/dehghan_lfu/' +
        'results_dehghan_lfu_alpha_0_6.npz',
        '/home/sjshin/programming/python/dehghan-cache/experiments/experiment2/dehghan_lfu/' +
        'results_dehghan_lfu_alpha_0_8.npz',
        '/home/sjshin/programming/python/dehghan-cache/experiments/experiment2/dehghan_lfu/' +
        'results_dehghan_lfu_alpha_1_0.npz',
        '/home/sjshin/programming/python/dehghan-cache/experiments/experiment2/dehghan_lfu/' +
        'results_dehghan_lfu_alpha_1_2.npz']
    results_files['LRU'] = [
        '/home/sjshin/programming/python/dehghan-cache/experiments/experiment2/lru/results_lru_alpha_0_4.npz',
        '/home/sjshin/programming/python/dehghan-cache/experiments/experiment2/lru/results_lru_alpha_0_6.npz',
        '/home/sjshin/programming/python/dehghan-cache/experiments/experiment2/lru/results_lru_alpha_0_8.npz',
        '/home/sjshin/programming/python/dehghan-cache/experiments/experiment2/lru/results_lru_alpha_1_0.npz',
        '/home/sjshin/programming/python/dehghan-cache/experiments/experiment2/lru/results_lru_alpha_1_2.npz']
    results_files['FIFO'] = [
        '/home/sjshin/programming/python/dehghan-cache/experiments/experiment2/fifo/results_fifo_alpha_0_4.npz',
        '/home/sjshin/programming/python/dehghan-cache/experiments/experiment2/fifo/results_fifo_alpha_0_6.npz',
        '/home/sjshin/programming/python/dehghan-cache/experiments/experiment2/fifo/results_fifo_alpha_0_8.npz',
        '/home/sjshin/programming/python/dehghan-cache/experiments/experiment2/fifo/results_fifo_alpha_1_0.npz',
        '/home/sjshin/programming/python/dehghan-cache/experiments/experiment2/fifo/results_fifo_alpha_1_2.npz']
    results_files['LFU'] = [
        '/home/sjshin/programming/python/dehghan-cache/experiments/experiment2/lfu/results_lfu_alpha_0_4.npz',
        '/home/sjshin/programming/python/dehghan-cache/experiments/experiment2/lfu/results_lfu_alpha_0_6.npz',
        '/home/sjshin/programming/python/dehghan-cache/experiments/experiment2/lfu/results_lfu_alpha_0_8.npz',
        '/home/sjshin/programming/python/dehghan-cache/experiments/experiment2/lfu/results_lfu_alpha_1_0.npz',
        '/home/sjshin/programming/python/dehghan-cache/experiments/experiment2/lfu/results_lfu_alpha_1_2.npz']
    output_file0 = 'results_us_beta_0.png'
    output_file1 = 'results_us_beta_1.png'
    xs = [0.4, 0.6, 0.8, 1.0, 1.2]
    us_beta_0_results = dict()
    us_beta_1_results = dict()
    for k in results_files.keys():
        us_beta_0_results[k] = [np.load(f)['u_sum_beta_0'].item() for f in results_files[k]]
        us_beta_1_results[k] = [np.load(f)['u_sum_beta_1'].item() for f in results_files[k]]
        logger.info('{} -> u_sum_beta_0: {}'.format(k, us_beta_0_results[k]))
        logger.info('{} -> u_sum_beta_1: {}'.format(k, us_beta_1_results[k]))
        pyplot.figure(0)
        pyplot.plot(xs, us_beta_0_results[k], label=k)
        pyplot.figure(1)
        pyplot.plot(xs, us_beta_1_results[k], label=k)
    pyplot.figure(0)
    pyplot.legend()
    pyplot.savefig(output_file0)
    pyplot.figure(1)
    pyplot.legend()
    pyplot.savefig(output_file1)


if __name__ == "__main__":
    main()
