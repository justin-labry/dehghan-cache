# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

from dehghan_cache.evaluation.numerical import *
from matplotlib import pyplot


def plot_results(input_files, output_file, labels, is_log_scale=True, fig_num=0):
    fs = [np.load(f) for f in input_files]
    objs_list = [f['objs'] for f in fs]
    objs_len = min(list(map(lambda objs: len(objs), objs_list)))
    xs = range(1, objs_len + 1)
    pyplot.figure(fig_num)
    for i, objs in enumerate(objs_list):
        pyplot.plot(xs, objs[:objs_len], label=labels[i])
    if is_log_scale:
        pyplot.xscale('log')
        pyplot.yscale('log')
    pyplot.grid()
    pyplot.legend(loc='lower center', ncol=2, bbox_to_anchor=(0.5, 1.02))
    pyplot.tight_layout()
    pyplot.savefig(output_file)


def plot_results_beta_0():
    input_file_optimal = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment6/dehghan/' +
                          'results_beta_0_optimal.npz')
    input_file_baseline = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment6/dehghan/' +
                           'results_beta_0_baseline.npz')
    input_file_dehghan = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment6/dehghan/' +
                          'results_beta_0_acc.npz')
    input_file_dehghan_moving = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment6/dehghan/' +
                                 'results_beta_0_moving.npz')
    input_file_lfu = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment6/lfu/' +
                      'results_beta_0_acc.npz')
    input_file_lfu_moving = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment6/lfu/' +
                             'results_beta_0_moving.npz')
    output_file = 'results_beta_0.png'
    labels = ['Theoretic optimal', 'Baseline', 'Dehghan\'s (total-average)', 'Dehghan\'s (moving-average)',
              'LFU (total-average)', 'LFU (moving-average)']
    is_log_scale = False
    plot_results([input_file_optimal, input_file_baseline, input_file_dehghan, input_file_dehghan_moving,
                  input_file_lfu, input_file_lfu_moving],
                 output_file, labels, is_log_scale, 0)


def plot_results_beta_1():
    input_file_optimal = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment6/dehghan/' +
                          'results_beta_1_optimal.npz')
    input_file_baseline = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment6/dehghan/' +
                           'results_beta_1_baseline.npz')
    input_file_dehghan = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment6/dehghan/' +
                          'results_beta_1_acc.npz')
    input_file_dehghan_moving = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment6/dehghan/' +
                                 'results_beta_1_moving.npz')
    input_file_lfu = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment6/lfu/' +
                      'results_beta_1_acc.npz')
    input_file_lfu_moving = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment6/lfu/' +
                             'results_beta_1_moving.npz')
    output_file = 'results_beta_1.png'
    labels = ['Theoretic optimal', 'Baseline', 'Dehghan\'s (total-average)', 'Dehghan\'s (moving-average)',
              'LFU (total-average)', 'LFU (moving-average)']
    is_log_scale = False
    plot_results([input_file_optimal, input_file_baseline, input_file_dehghan, input_file_dehghan_moving,
                  input_file_lfu, input_file_lfu_moving],
                 output_file, labels, is_log_scale, 1)


def plot_results_beta_10():
    input_file_optimal = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment6/dehghan/' +
                          'results_beta_10_optimal.npz')
    input_file_baseline = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment6/dehghan/' +
                           'results_beta_10_baseline.npz')
    input_file_dehghan = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment6/dehghan/' +
                          'results_beta_10_acc.npz')
    input_file_dehghan_moving = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment6/dehghan/' +
                                 'results_beta_10_moving.npz')
    input_file_lfu = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment6/lfu/' +
                      'results_beta_inf_acc.npz')
    input_file_lfu_moving = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment6/lfu/' +
                             'results_beta_inf_moving.npz')
    output_file = 'results_beta_10.png'
    labels = ['Theoretic optimal', 'Baseline', 'Dehghan\'s (total-average)', 'Dehghan\'s (moving-average)',
              'LFU (total-average)', 'LFU (moving-average)']
    is_log_scale = False
    plot_results([input_file_optimal, input_file_baseline, input_file_dehghan, input_file_dehghan_moving,
                  input_file_lfu, input_file_lfu_moving],
                 output_file, labels, is_log_scale, 2)


def plot_results_beta_inf():
    input_file_optimal = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment6/dehghan/' +
                          'results_beta_inf_optimal.npz')
    input_file_baseline = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment6/dehghan/' +
                           'results_beta_inf_baseline.npz')
    input_file_dehghan = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment6/dehghan/' +
                          'results_beta_inf_acc.npz')
    input_file_dehghan_moving = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment6/dehghan/' +
                                 'results_beta_inf_moving.npz')
    input_file_lfu = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment6/lfu/' +
                      'results_beta_inf_acc.npz')
    input_file_lfu_moving = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment6/lfu/' +
                             'results_beta_inf_moving.npz')
    output_file = 'results_beta_inf.png'
    labels = ['Theoretic optimal', 'Baseline', 'Dehghan\'s (total-average)', 'Dehghan\'s (moving-average)',
              'LFU (total-average)', 'LFU (moving-average)']
    is_log_scale = False
    plot_results([input_file_optimal, input_file_baseline, input_file_dehghan, input_file_dehghan_moving,
                  input_file_lfu, input_file_lfu_moving],
                 output_file, labels, is_log_scale, 3)


if __name__ == "__main__":
    plot_results_beta_0()
    plot_results_beta_1()
    plot_results_beta_10()
    plot_results_beta_inf()
