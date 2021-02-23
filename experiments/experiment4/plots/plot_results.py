# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

from dehghan_cache.evaluation.numerical import *
from matplotlib import pyplot


def plot_results(input_files, output_file, labels, is_log_scale=True, fig_num=0):
    fs = [np.load(f) for f in input_files]
    hs_list = [f['hit_probs'] for f in fs]
    xs = range(1, len(hs_list[0]) + 1)
    pyplot.figure(fig_num)
    for i, hs in enumerate(hs_list):
        pyplot.plot(xs, hs, label=labels[i])
    if is_log_scale:
        pyplot.xscale('log')
        pyplot.yscale('log')
    pyplot.legend()
    pyplot.savefig(output_file)


def plot_results_prop_fair_config_s1():
    input_file_numerical = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment4/numerical/' +
                            'numerical_prop_fair_config_s1.npz')
    input_file_simulation = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment4/' +
                             'dehghan_prop_fair/dehghan_prop_fair_config_s1.npz')
    output_file = 'results_prop_fair_config_s1.png'
    labels = ['Numerical', 'Simulation']
    is_log_scale = False
    plot_results([input_file_numerical, input_file_simulation], output_file, labels, is_log_scale, 0)


def plot_results_prop_fair_config_s2():
    input_file_numerical = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment4/numerical/' +
                            'numerical_prop_fair_config_s2.npz')
    input_file_simulation = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment4/' +
                             'dehghan_prop_fair/dehghan_prop_fair_config_s2.npz')
    output_file = 'results_prop_fair_config_s2.png'
    labels = ['Numerical', 'Simulation']
    is_log_scale = False
    plot_results([input_file_numerical, input_file_simulation], output_file, labels, is_log_scale, 1)


def plot_results_max_min_fair_config_s1():
    input_file_numerical = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment4/numerical/' +
                            'numerical_max_min_fair_config_s1.npz')
    input_file_simulation = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment4/' +
                             'dehghan_max_min_fair/dehghan_max_min_fair_config_s1.npz')
    output_file = 'results_max_min_fair_config_s1.png'
    labels = ['Numerical', 'Simulation']
    is_log_scale = False
    plot_results([input_file_numerical, input_file_simulation], output_file, labels, is_log_scale, 2)


def plot_results_max_min_fair_config_s2():
    input_file_numerical = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment4/numerical/' +
                            'numerical_max_min_fair_config_s2.npz')
    input_file_simulation = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment4/' +
                             'dehghan_max_min_fair/dehghan_max_min_fair_config_s2.npz')
    output_file = 'results_max_min_fair_config_s2.png'
    labels = ['Numerical', 'Simulation']
    is_log_scale = False
    plot_results([input_file_numerical, input_file_simulation], output_file, labels, is_log_scale, 3)


if __name__ == "__main__":
    plot_results_prop_fair_config_s1()
    plot_results_prop_fair_config_s2()
    plot_results_max_min_fair_config_s1()
    plot_results_max_min_fair_config_s2()
