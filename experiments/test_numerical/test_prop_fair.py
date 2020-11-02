# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

from dehghan_cache.evaluation.numerical import *


def main():
    output_file_names = ['results_prop_fair_fig_5']
    z = 0.8
    ns = [10000]
    bs = [1000]
    alphas = [0.0007758692853551643]
    for i in range(0, len(ns)):
        n, b, alpha, output_file_name = ns[i], bs[i], alphas[i], output_file_names[i]
        ws = np.array([1. / (float(i) ** z) for i in range(1, n + 1)])
        ws = ws / np.sum(ws)
        ss = np.ones(shape=(n,), dtype=np.int)
        t_c = 1. / alpha
        beta = 1.
        hit_probs = compute_hit_probs(ws, ss, b, alg_type='proportionally-fair', t_c=t_c)
        hit_probs_ = compute_hit_probs(ws, ss, b, alg_type='utility-driven', utility_type='beta-fairness', alpha=alpha,
                                       beta=beta)
        is_ = range(1, n + 1)
        np.savez(output_file_name, is_=is_, hit_probs=hit_probs, hit_probs_utility=hit_probs_)


if __name__ == "__main__":
    main()
