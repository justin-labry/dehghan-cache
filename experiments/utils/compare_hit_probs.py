# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

import numpy as np

from matplotlib import pyplot


def main():
    input_file_name_0 = '/home/sjshin/programming/python/dehghan-cache/experiments/test_lfu/perf_test_results.npz'
    input_file_name_1 = ('/home/sjshin/programming/python/dehghan-cache/experiments/test_lfu_dehghan/' +
                         'perf_test_results.npz')
    output_file_name = 'results.png'
    legend_0 = 'LFU'
    legend_1 = 'Utility-driven LFU'
    input_file_names = [input_file_name_0, input_file_name_1]
    legends = [legend_0, legend_1]
    plot_size_x = 1000000

    for input_file_name in input_file_names:
        npz_file = np.load(input_file_name)
        xs = npz_file['x']
        ys = npz_file['y']
        if len(xs) <= plot_size_x:
            pyplot.plot(xs, ys)
    pyplot.legend(legends)
    pyplot.savefig(output_file_name)


if __name__ == "__main__":
    main()
