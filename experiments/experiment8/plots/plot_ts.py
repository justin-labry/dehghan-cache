# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

from dehghan_cache.evaluation.numerical import *
from matplotlib import pyplot


def plot_results(input_files, output_file, labels, fig_num=0):
    fs = [np.load(f) for f in input_files]
    ts_list = [f['ts'] for f in fs]
    ts_len = min(list(map(lambda objs: len(objs), ts_list)))
    xs = range(1, ts_len + 1)
    pyplot.figure(fig_num)
    for i, ts in enumerate(ts_list):
        pyplot.plot(xs, ts[:ts_len], label=labels[i])
    pyplot.grid()
    pyplot.legend()
    pyplot.tight_layout()
    pyplot.savefig(output_file)


def plot_ts_beta_2():
    input_ts_file_ws1 = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment8/numerical/results/' +
                         'optimal_ts_beta_2_ws1.npz')
    input_ts_file_ws2 = ('/home/sjshin/programming/python/dehghan-cache/experiments/experiment8/numerical/results/' +
                         'optimal_ts_beta_2_ws2.npz')
    output_file = 'results/ts_beta_2.png'
    labels = ['Subworkload 1', 'Subworkload 2']
    plot_results([input_ts_file_ws1, input_ts_file_ws2], output_file, labels, 0)


if __name__ == "__main__":
    plot_ts_beta_2()
