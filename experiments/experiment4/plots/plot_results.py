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
                            'prop_fair_config_s1.npz')
    input_file_simulation_1 = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment4/' +
                               'dehghan_prop_fair/prop_fair_config_s1.npz')
    input_file_simulation_2 = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment4/' +
                               'dehghan_prop_fair/prop_fair_config_s1_reset.npz')
    output_file = 'results_prop_fair_config_s1.png'
    labels = ['Numerical', 'Simulation (Non-reset Mode)', 'Simulation (Reset Mode)']
    is_log_scale = False
    plot_results([input_file_numerical, input_file_simulation_1, input_file_simulation_2], output_file, labels,
                 is_log_scale, 0)


def plot_results_prop_fair_config_s2():
    input_file_numerical = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment4/numerical/' +
                            'prop_fair_config_s2.npz')
    input_file_simulation_1 = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment4/' +
                               'dehghan_prop_fair/prop_fair_config_s2.npz')
    input_file_simulation_2 = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment4/' +
                               'dehghan_prop_fair/prop_fair_config_s2_reset.npz')
    output_file = 'results_prop_fair_config_s2.png'
    labels = ['Numerical', 'Simulation (Non-reset Mode)', 'Simulation (Reset Mode)']
    is_log_scale = False
    plot_results([input_file_numerical, input_file_simulation_1, input_file_simulation_2], output_file, labels,
                 is_log_scale, 1)


def plot_results_max_min_fair_config_s1():
    input_file_numerical = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment4/numerical/' +
                            'max_min_fair_config_s1.npz')
    input_file_simulation_1 = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment4/' +
                               'dehghan_max_min_fair/max_min_fair_config_s1.npz')
    input_file_simulation_2 = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment4/' +
                               'dehghan_max_min_fair/max_min_fair_config_s1_inf_beta.npz')
    input_file_simulation_3 = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment4/' +
                               'dehghan_max_min_fair/max_min_fair_config_s1_reset.npz')
    input_file_simulation_4 = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment4/' +
                               'dehghan_max_min_fair/max_min_fair_config_s1_reset_inf_beta.npz')

    output_file = 'results_max_min_fair_config_s1.png'
    labels = ['Numerical', 'Simulation (Beta = 10 / Non-reset mode)', 'Simulation (Beta = infinity / Non-reset mode)',
              'Simulation (Beta = 10 / Reset mode)', 'Simulation (Beta = infinity / Reset mode)']
    is_log_scale = False
    plot_results([input_file_numerical, input_file_simulation_1, input_file_simulation_2, input_file_simulation_3,
                  input_file_simulation_4], output_file, labels, is_log_scale, 2)


def plot_results_max_min_fair_config_s2():
    input_file_numerical = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment4/numerical/' +
                            'max_min_fair_config_s2.npz')
    input_file_simulation_1 = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment4/' +
                               'dehghan_max_min_fair/max_min_fair_config_s2.npz')
    input_file_simulation_2 = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment4/' +
                               'dehghan_max_min_fair/max_min_fair_config_s2_inf_beta.npz')
    input_file_simulation_3 = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment4/' +
                               'dehghan_max_min_fair/max_min_fair_config_s2_reset.npz')
    input_file_simulation_4 = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment4/' +
                               'dehghan_max_min_fair/max_min_fair_config_s2_reset_inf_beta.npz')

    output_file = 'results_max_min_fair_config_s2.png'
    labels = ['Numerical', 'Simulation (Beta = 10 / Non-reset mode)', 'Simulation (Beta = infinity / Non-reset mode)',
              'Simulation (Beta = 10 / Reset mode)', 'Simulation (Beta = infinity / Reset mode)']
    is_log_scale = False
    plot_results([input_file_numerical, input_file_simulation_1, input_file_simulation_2, input_file_simulation_3,
                  input_file_simulation_4], output_file, labels, is_log_scale, 3)


if __name__ == "__main__":
    plot_results_prop_fair_config_s1()
    plot_results_prop_fair_config_s2()
    plot_results_max_min_fair_config_s1()
    plot_results_max_min_fair_config_s2()
