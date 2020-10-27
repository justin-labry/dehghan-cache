# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

from dehghan_cache.evaluation.numerical import *
from matplotlib import pyplot


def plot_results(input_file_numerical, input_file_simulation, output_file, legends, is_log_scale=True):
    file_numerical = np.load(input_file_numerical)
    file_simulation = np.load(input_file_simulation)
    hit_probs = file_numerical['hit_probs']
    hit_probs_utility = file_numerical['hit_probs_utility']
    hit_probs_simulation = file_simulation['hit_probs']
    xs = range(1, len(hit_probs) + 1)
    pyplot.plot(xs, hit_probs_simulation)
    pyplot.plot(xs, hit_probs)
    pyplot.plot(xs, hit_probs_utility)

    if is_log_scale:
        pyplot.xscale('log')
        pyplot.yscale('log')

    pyplot.legend(legends)
    pyplot.savefig(output_file)


def plot_results_lru_n1e3():
    input_file_numerical = ('/home/sjshin/programming/python/dehghan-cache/experiments/test_numerical/' +
                            'results_lru_n1e3.npz')
    input_file_simulation = ('/home/sjshin/programming/python/dehghan-cache/experiments/test_lru/' +
                             'results_lru_n1e3.npz')
    output_file = 'results_lru_n1e3.png'
    legends = ['LRU', 'LRU (Utility-driven)']
    # legends = ['LRU (Simulation)', 'LRU', 'LRU (Utility-driven)']
    is_log_scale = True
    plot_results(input_file_numerical, input_file_simulation, output_file, legends, is_log_scale)


def plot_results_lru_n1e4():
    input_file_numerical = ('/home/sjshin/programming/python/dehghan-cache/experiments/test_numerical/' +
                            'results_lru_n1e4.npz')
    input_file_simulation = ('/home/sjshin/programming/python/dehghan-cache/experiments/test_lru/' +
                             'results_lru_n1e4.npz')
    output_file = 'results_lru_n1e4.png'
    # legends = ['LRU', 'LRU (Utility-driven)']
    legends = ['LRU (Simulation)', 'LRU', 'LRU (Utility-driven)']
    is_log_scale = True
    plot_results(input_file_numerical, input_file_simulation, output_file, legends, is_log_scale)


def plot_results_fifo_n1e4():
    input_file_numerical = ('/home/sjshin/programming/python/dehghan-cache/experiments/test_numerical/' +
                            'results_fifo_n1e4.npz')
    input_file_simulation = ('/home/sjshin/programming/python/dehghan-cache/experiments/test_fifo/' +
                             'results_fifo_n1e4.npz')
    output_file = 'results_fifo_n1e4.png'
    legends = ['FIFO', 'FIFO (Utility-driven)']
    # legends = ['FIFO (Simulation)', 'FIFO', 'FIFO (Utility-driven)']
    is_log_scale = True
    plot_results(input_file_numerical, input_file_simulation, output_file, legends, is_log_scale)


def plot_results_prop_fair_n1e4():
    input_file_numerical = ('/home/sjshin/programming/python/dehghan-cache/experiments/test_numerical/' +
                            'results_prop_fair_n1e4.npz')
    input_file_simulation = ('/home/sjshin/programming/python/dehghan-cache/experiments/test_fifo/' +
                             'results_prop_fair_n1e4.npz')
    output_file = 'results_prop_fair_n1e4.png'
    legends = ['Proportionally fair', 'Proportionally fair (Utility-driven)']
    # legends = ['Proportionally fair (Simulation)', 'Proportionally fair', 'Proportionally fair (Utility-driven)']
    is_log_scale = True
    plot_results(input_file_numerical, input_file_simulation, output_file, legends, is_log_scale)


def plot_results_max_min_fair_n1e4():
    input_file_numerical = ('/home/sjshin/programming/python/dehghan-cache/experiments/test_numerical/' +
                            'results_max_min_fair_n1e4.npz')
    input_file_simulation = ('/home/sjshin/programming/python/dehghan-cache/experiments/test_fifo/' +
                             'results_max_min_fair_n1e4.npz')
    output_file = 'results_max_min_fair_n1e4.png'
    legends = ['Max-min fair', 'Max-min fair (Utility-driven)']
    # legends = ['Max-min fair (Simulation)', 'Max-min fair', 'Max-min fair (Utility-driven)']
    is_log_scale = True
    plot_results(input_file_numerical, input_file_simulation, output_file, legends, is_log_scale)


if __name__ == "__main__":
    # plot_results_lru_n1e3()
    plot_results_lru_n1e4()
    # plot_results_fifo_n1e4()
    # plot_results_prop_fair_n1e4()
    # plot_results_max_min_fair_n1e4()
