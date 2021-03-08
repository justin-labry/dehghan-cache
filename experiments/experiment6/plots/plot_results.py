# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

from dehghan_cache.evaluation.numerical import *
from matplotlib import pyplot


def plot_results(input_files, output_file, labels, is_log_scale=True, fig_num=0):
    fs = [np.load(f) for f in input_files]
    objs_list = [f['objs'] for f in fs]
    xs = range(1, len(objs_list[0]) + 1)
    pyplot.figure(fig_num)
    for i, objs in enumerate(objs_list):
        pyplot.plot(xs, objs, label=labels[i])
    if is_log_scale:
        pyplot.xscale('log')
        pyplot.yscale('log')
    pyplot.grid()
    pyplot.legend()
    pyplot.savefig(output_file)


def plot_results_beta_0():
    input_file_numerical = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment6/dehghan/' +
                            'results_beta_0_numerical.npz')
    input_file_simulation = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment6/dehghan/' +
                             'results_beta_0.npz')
    output_file = 'results_beta_0.png'
    labels = ['Numerical', 'Simulation (Dehghan\'s)']
    is_log_scale = False
    plot_results([input_file_numerical, input_file_simulation], output_file, labels, is_log_scale, 0)


def plot_results_beta_1():
    input_file_numerical = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment6/dehghan/' +
                            'results_beta_1_numerical.npz')
    input_file_simulation = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment6/dehghan/' +
                             'results_beta_1.npz')
    output_file = 'results_beta_1.png'
    labels = ['Numerical', 'Simulation (Dehghan\'s)']
    is_log_scale = False
    plot_results([input_file_numerical, input_file_simulation], output_file, labels, is_log_scale, 1)


if __name__ == "__main__":
    plot_results_beta_0()
    plot_results_beta_1()

