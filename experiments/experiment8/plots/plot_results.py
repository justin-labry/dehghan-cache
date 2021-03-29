# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

from dehghan_cache.evaluation.numerical import *
from matplotlib import pyplot


def plot_results(input_files, output_file, labels, is_log_scale=True, fig_num=0, ylim=None):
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
    if ylim:
        pyplot.ylim(ylim)
    pyplot.grid()
    pyplot.legend(loc='lower center', ncol=2, bbox_to_anchor=(0.5, 1.02))
    pyplot.tight_layout()
    pyplot.savefig(output_file)


def plot_results_beta_0_s1():
    input_file_optimal = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment8/dehghan/results/' +
                          'gns_beta0_s1_optimal.npz')
    input_file_baseline = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment8/dehghan/results/' +
                           'gns_beta0_s1_baseline.npz')
    input_file_dehghan = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment8/dehghan/results/' +
                          'gns_beta0_s1_acc.npz')
    input_file_dehghan_moving = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment8/dehghan/' +
                                 'results/gns_beta0_s1_moving.npz')
    input_file_lfu = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment8/lfu/results/' +
                      'gns_beta0_s1_acc.npz')
    input_file_lfu_moving = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment8/lfu/results/' +
                             'gns_beta0_s1_moving.npz')
    output_file = 'results/beta0_s1.png'
    labels = ['Theoretic optimal', 'Baseline', 'Dehghan\'s (total-average)', 'Dehghan\'s (moving-average)',
              'LFU (total-average)', 'LFU (moving-average)']
    is_log_scale = False
    plot_results([input_file_optimal, input_file_baseline, input_file_dehghan, input_file_dehghan_moving,
                  input_file_lfu, input_file_lfu_moving],
                 output_file, labels, is_log_scale, 0)


def plot_results_beta_0_s2():
    input_file_optimal = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment8/dehghan/results/' +
                          'gns_beta0_s2_optimal.npz')
    input_file_baseline = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment8/dehghan/results/' +
                           'gns_beta0_s2_baseline.npz')
    input_file_dehghan = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment8/dehghan/results/' +
                          'gns_beta0_s2_acc.npz')
    input_file_dehghan_moving = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment8/dehghan/' +
                                 'results/gns_beta0_s2_moving.npz')
    input_file_lfu = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment8/lfu/results/' +
                      'gns_beta0_s2_acc.npz')
    input_file_lfu_moving = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment8/lfu/results/' +
                             'gns_beta0_s2_moving.npz')
    output_file = 'results/beta0_s2.png'
    labels = ['Theoretic optimal', 'Baseline', 'Dehghan\'s (total-average)', 'Dehghan\'s (moving-average)',
              'LFU (total-average)', 'LFU (moving-average)']
    is_log_scale = False
    plot_results([input_file_optimal, input_file_baseline, input_file_dehghan, input_file_dehghan_moving,
                  input_file_lfu, input_file_lfu_moving],
                 output_file, labels, is_log_scale, 1)


def plot_results_beta_0_ns():
    input_file_optimal = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment8/dehghan/results/' +
                          'gns_beta0_ns_optimal.npz')
    input_file_baseline = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment8/dehghan/results/' +
                           'gns_beta0_ns_baseline.npz')
    input_file_dehghan = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment8/dehghan/results/' +
                          'gns_beta0_ns_acc.npz')
    input_file_dehghan_moving = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment8/dehghan/' +
                                 'results/gns_beta0_ns_moving.npz')
    input_file_lfu = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment8/lfu/results/' +
                      'gns_beta0_ns_acc.npz')
    input_file_lfu_moving = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment8/lfu/results/' +
                             'gns_beta0_ns_moving.npz')
    output_file = 'results/beta0_ns.png'
    labels = ['Theoretic optimal', 'Baseline', 'Dehghan\'s (total-average)', 'Dehghan\'s (moving-average)',
              'LFU (total-average)', 'LFU (moving-average)']
    is_log_scale = False
    plot_results([input_file_optimal, input_file_baseline, input_file_dehghan, input_file_dehghan_moving,
                  input_file_lfu, input_file_lfu_moving],
                 output_file, labels, is_log_scale, 2, (0., 1.1))


if __name__ == "__main__":
    plot_results_beta_0_s1()
    plot_results_beta_0_s2()
    plot_results_beta_0_ns()
