# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

from dehghan_cache.evaluation.numerical import *
from matplotlib import pyplot


def main():
    output_file_name = 'results_prop_fair.png'
    is_log_scale = False
    z = 0.8
    n = 10000
    ws = np.array([1. / (float(i) ** z) for i in range(1, n + 1)])
    ws = ws / np.sum(ws)
    ss = np.ones(shape=(n, ), dtype=np.int)
    b = 1000
    alpha = 0.0007758692853551643
    t_c = 1. / alpha
    beta = 1.
    hit_probs = compute_hit_probs(ws, ss, b, alg_type='Proportionally-fair', t_c=t_c)
    hit_probs_ = compute_hit_probs(ws, ss, b, alg_type='Utility-driven', utility_type='beta-fairness', alpha=alpha,
                                   beta=beta)
    xs = range(1, n + 1)
    pyplot.plot(xs, hit_probs)
    pyplot.plot(xs, hit_probs_)

    if is_log_scale:
        pyplot.xscale('log')
        pyplot.yscale('log')

    pyplot.legend(['Proportionally fair', 'Proportionally fair (Utility-driven)'])
    pyplot.savefig(output_file_name)


if __name__ == "__main__":
    main()
