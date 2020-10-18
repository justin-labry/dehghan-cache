# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

import numpy as np

from matplotlib import pyplot


def main():
    file_path = '/home/sjshin/programming/python/dehghan-cache/experiments/test_lfu/perf_test_results.npz'
    print_size_x = 100
    plot_size_x = 1000000
    npz_file = np.load(file_path)
    xs = npz_file['x']
    ys = npz_file['y']

    if len(xs) <= print_size_x:
        print(ys)

    if len(xs) <= plot_size_x:
        pyplot.plot(xs, ys)


if __name__ == "__main__":
    main()
