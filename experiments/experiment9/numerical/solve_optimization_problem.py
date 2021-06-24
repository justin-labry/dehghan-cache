# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

from dehghan_cache.evaluation.numerical import *


def solve_optimization_problem(ws, ss, b, utility_type, beta=1., w_norm=0., epsilon=1e-6, alpha_0=1., alpha_min=0.,
                               alpha_max=1e3) -> tuple:
    ws_ = ws if w_norm <= 0. else ws / np.sum(ws) * w_norm
    alpha = compute_alpha(ws_, ss, b, alpha_0=alpha_0, alpha_min=alpha_min, alpha_max=alpha_max,
                          utility_type='beta-fairness', beta=beta)
    alg_type = 'utility_driven'
    hs = compute_hit_probs(ws_, ss, b, alg_type=alg_type, utility_type=utility_type, alpha=alpha, beta=beta)
    utility = sum([uf.BetaFairnessUtilityFunction.compute_u_(ws[i], hs[i], beta, epsilon) for i in range(0, len(ws))])
    return alpha, utility, hs


def solve_problem_workload_1(beta=1., w_norm=0., alpha_0=1., alpha_min=0., alpha_max=1e6, is_reset=True):
    n_0 = 500
    n_1 = 500
    w_0 = 2.
    w_1 = 1.
    z_0 = 0.8
    z_1 = 0.7
    rate_0 = 0.1
    rate_1 = 0.9
    weights_0 = np.array([w_0 for i in range(1, n_0 + 1)])
    weights_1 = np.array([w_1 for i in range(1, n_1 + 1)])
    lambdas_0 = np.array([1. / (float(i) ** z_0) for i in range(1, n_0 + 1)])
    lambdas_1 = np.array([1. / (float(i) ** z_1) for i in range(1, n_1 + 1)])
    lambdas_0 = lambdas_0 / np.sum(lambdas_0) * rate_0
    lambdas_1 = lambdas_1 / np.sum(lambdas_1) * rate_1
    weights = np.concatenate((np.array([0.]), weights_0, weights_1))
    lambdas = np.concatenate((np.array([0.]), lambdas_0, lambdas_1))
    ws = weights * lambdas
    ss = np.array([1. for i in range(0, n_0 + n_1 + 1)])
    b = 50
    utility_type = 'beta-fairness'
    epsilon = 1e-6
    alpha, utility, hs = solve_optimization_problem(ws, ss, b, utility_type, beta=beta, w_norm=w_norm, epsilon=epsilon,
                                                    alpha_0=alpha_0, alpha_min=alpha_min, alpha_max=alpha_max)
    hs_baseline = np.array([0. for _ in range(0, n_0 + n_1 + 1)])
    utility_baseline = sum([uf.BetaFairnessUtilityFunction.compute_u_(ws[i], hs_baseline[i], beta, epsilon) for i in
                            range(0, len(ws))])
    print('Utility function: {} / beta: {} / alpha: {} / utility: {} / baseline utility: {} / expected cache size: {}'.
          format(utility_type, beta, alpha, utility, utility_baseline, np.sum(hs * ss)))
    # if is_reset:
    #     ts = np.array([-1. / lambdas[i] * math.log(1. - hs[i]) for i in range(1, len(hs))])
    # else:
    #     ts = np.array([-1. / lambdas[i] * (1. - 1. / (1. - hs[i])) for i in range(1, len(hs))])
    # file_name = 'results/optimal_ts_beta_{}_ws1'.format(int(beta))
    # np.savez(file_name, ts=ts)


def solve_problem_workload_2(beta=1., w_norm=0., alpha_0=1., alpha_min=0., alpha_max=1e6, is_reset=True):
    n_0 = 500
    n_1 = 500
    w_0 = 2.
    w_1 = 1.
    z_0 = 0.8
    z_1 = 0.7
    rate_0 = 1.5
    rate_1 = 0.5
    weights_0 = np.array([w_0 for i in range(1, n_0 + 1)])
    weights_1 = np.array([w_1 for i in range(1, n_1 + 1)])
    lambdas_0 = np.array([1. / (float(i) ** z_0) for i in range(1, n_0 + 1)])
    lambdas_1 = np.array([1. / (float(i) ** z_1) for i in range(1, n_1 + 1)])
    lambdas_0 = lambdas_0 / np.sum(lambdas_0) * rate_0
    lambdas_1 = lambdas_1 / np.sum(lambdas_1) * rate_1
    weights = np.concatenate((np.array([0.]), weights_0, weights_1))
    lambdas = np.concatenate((np.array([0.]), lambdas_0, lambdas_1))
    ws = weights * lambdas
    ss = np.array([1. for i in range(0, n_0 + n_1 + 1)])
    b = 50
    utility_type = 'beta-fairness'
    epsilon = 1e-6
    alpha, utility, hs = solve_optimization_problem(ws, ss, b, utility_type, beta=beta, w_norm=w_norm, epsilon=epsilon,
                                                    alpha_0=alpha_0, alpha_min=alpha_min, alpha_max=alpha_max)
    hs_baseline = np.array([0. for _ in range(0, n_0 + n_1 + 1)])
    utility_baseline = sum([uf.BetaFairnessUtilityFunction.compute_u_(ws[i], hs_baseline[i], beta, epsilon) for i in
                            range(0, len(ws))])
    print('Utility function: {} / beta: {} / alpha: {} / utility: {} / baseline utility: {} / expected cache size: {}'.
          format(utility_type, beta, alpha, utility, utility_baseline, np.sum(hs * ss)))
    # if is_reset:
    #     ts = np.array([-1. / lambdas[i] * math.log(1. - hs[i]) for i in range(1, len(hs))])
    # else:
    #     ts = np.array([-1. / lambdas[i] * (1. - 1. / (1. - hs[i])) for i in range(1, len(hs))])
    # file_name = 'results/optimal_ts_beta_{}_ws2'.format(int(beta))
    # np.savez(file_name, ts=ts)


if __name__ == "__main__":
    solve_problem_workload_1(beta=0.)
    solve_problem_workload_2(beta=0.)
    solve_problem_workload_1(beta=1.)
    solve_problem_workload_2(beta=1.)
    solve_problem_workload_1(beta=2.)
    solve_problem_workload_2(beta=2.)
    solve_problem_workload_1(beta=10., alpha_max=1e12)
    solve_problem_workload_2(beta=10., alpha_max=1e12)
