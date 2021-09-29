# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

from dehghan_cache.cost_function import *
from dehghan_cache.evaluation.numerical import *
from scipy import optimize


def compute_u_prime_inverse_elastic(i, x, b_star, ws, ss, utility_type='beta-fairness', beta=1., epsilon=1e-6):
    if utility_type == 'lru':
        return uf.LruUtilityFunction.compute_u_prime_inverse_(ws[i], ss[i], x, epsilon)
    elif utility_type == 'fifo':
        return uf.FifoUtilityFunction.compute_u_prime_inverse_(ws[i], ss[i], x, epsilon)
    else:
        return (uf.BetaFairnessUtilityFunction.
                compute_u_prime_inverse_(ws[i], ss[i], x, epsilon, beta, ws, ss, len(ws), b_star, i))


def compute_b_star(ws, ss, b, utility_type, beta, c_type, c_coeff, epsilon=1e-6, xtol=1e-8, maxiter=500,
                   brute_margin=10) -> float:
    if utility_type == 'beta-fairness' and beta == 0.:
        n = len(ws)
        if c_type == 'linear':
            is_ordered = sorted(range(1, n), key=lambda i: ws[i] / ss[i], reverse=True)
            b_star = 0.
            for i_ in is_ordered:
                if ws[i_] / ss[i_] >= c_coeff:
                    b_star += ss[i_]
                else:
                    break
            if b_star < b:
                b_star = b
        else:
            b_max = float(n - 1)

            def f(b_star_):
                is_ordered_ = sorted(range(1, n), key=lambda i: ws[i] / ss[i], reverse=True)
                sum_u = 0.
                sum_s = 0.
                c = compute_c(c_type, c_coeff, b_star_ - b)
                for i__ in zip(is_ordered_):
                    s = ss[i__]
                    if sum_s + s <= b_star_:
                        sum_u += ws[i__]
                        sum_s += s
                    elif sum_s < b:
                        sum_u += ws[i__] * (b - sum_s) / s
                    else:
                        break
                return -1. * (sum_u - c)

            res = optimize.minimize_scalar(f, bounds=[b, b_max], method='bounded')
            b_star_0 = round(float(res.x))
            b_star_l = max(b_star_0 - float(brute_margin), b)
            b_star_u = min(b_star_0 + float(brute_margin), b_max)
            b_star = optimize.brute(f, ranges=(slice(b_star_l, b_star_u, 1.), ), finish=None)
        return b_star

    def compute_u_prime_inverse(i, x, b_star_):
        return compute_u_prime_inverse_elastic(i, x, b_star_, ws, ss, utility_type, beta, epsilon)

    def f(b_star_):
        return sum([ss[i] * compute_u_prime_inverse(i, ss[i] * compute_c_prime(c_type, c_coeff, b_star_ - b), b_star_)
                    for i in range(1, len(ws))])

    # Solves b_star = f(b_star) through a fixed point iteration method
    b_star = optimize.fixed_point(f, b, xtol=xtol, maxiter=maxiter)

    return b_star.item()


def solve_optimization_problem_elastic(ws, ss, b_star, b, utility_type, c_type, c_coeff, beta=1., w_norm=0.,
                                       epsilon=1e-6) -> tuple:
    ws_ = ws if w_norm <= 0. else ws / np.sum(ws) * w_norm
    alpha = compute_c_prime(c_type, c_coeff, b_star - b)
    alg_type = 'utility_driven'
    hs = compute_hit_probs(ws_, ss, b_star, alg_type=alg_type, utility_type=utility_type, alpha=alpha, beta=beta)
    utility = sum([uf.BetaFairnessUtilityFunction.compute_u_(ws[i], hs[i], beta, epsilon) for i in range(0, len(ws))])
    return alpha, utility, hs


def solve_problem_workload_1(beta=1., w_norm=0., is_reset=True, xtol=1e-8, maxiter=500, brute_margin=10):
    n_0 = 50
    n_1 = 50
    w_0 = 5.
    w_1 = 1.
    z_0 = 0.8
    z_1 = 0.7
    rate_0 = 0.01
    rate_1 = 1.0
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
    b = 5
    utility_type = 'beta-fairness'
    epsilon = 1e-6
    c_type = 'linear'  # Among 'linear', 'square', 'cubic' and 'exponential'
    c_coeff = 0.01
    b_star = compute_b_star(ws, ss, b, utility_type, beta, c_type, c_coeff, epsilon, xtol, maxiter, brute_margin)
    alpha, utility, hs = solve_optimization_problem_elastic(ws, ss, b_star, b, utility_type, c_type, c_coeff, beta=beta,
                                                            w_norm=w_norm, epsilon=epsilon)
    hs_baseline = np.array([0. for _ in range(0, n_0 + n_1 + 1)])
    utility_baseline = sum([uf.BetaFairnessUtilityFunction.compute_u_(ws[i], hs_baseline[i], beta, epsilon) for i in
                            range(0, len(ws))])
    c = compute_c(c_type, c_coeff, b_star - b)
    obj = utility - c
    obj_baseline = utility_baseline - c
    print('Utility function: {} / beta: {} / alpha: {} / b_star: {} / utility: {} / obj: {} / baseline obj: {} / '
          'extra cache cost: {} / expected cache size: {}'.
          format(utility_type, beta, alpha, b_star, utility, obj, obj_baseline, c, np.sum(hs * ss)))


def solve_problem_workload_2(beta=1., w_norm=0., is_reset=True, xtol=1e-8, maxiter=500, brute_margin=10):
    n_0 = 50
    n_1 = 50
    w_0 = 5.
    w_1 = 1.
    z_0 = 0.8
    z_1 = 0.7
    rate_0 = 0.02
    rate_1 = 1.0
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
    b = 5
    utility_type = 'beta-fairness'
    epsilon = 1e-6
    c_type = 'linear'  # Among 'linear', 'square', 'cubic' and 'exponential'
    c_coeff = 0.01
    b_star = compute_b_star(ws, ss, b, utility_type, beta, c_type, c_coeff, epsilon, xtol, maxiter, brute_margin)
    alpha, utility, hs = solve_optimization_problem_elastic(ws, ss, b_star, b, utility_type, c_type, c_coeff, beta=beta,
                                                            w_norm=w_norm, epsilon=epsilon)
    hs_baseline = np.array([0. for _ in range(0, n_0 + n_1 + 1)])
    utility_baseline = sum([uf.BetaFairnessUtilityFunction.compute_u_(ws[i], hs_baseline[i], beta, epsilon) for i in
                            range(0, len(ws))])
    c = compute_c(c_type, c_coeff, b_star - b)
    obj = utility - c
    obj_baseline = utility_baseline - c
    print('Utility function: {} / beta: {} / alpha: {} / b_star: {} / utility: {} / obj: {} / baseline obj: {} / '
          'extra cache cost: {} / expected cache size: {}'.
          format(utility_type, beta, alpha, b_star, utility, obj, obj_baseline, c, np.sum(hs * ss)))


def solve_problem_workload_3(beta=1., w_norm=0., is_reset=True, xtol=1e-8, maxiter=500, brute_margin=10):
    n_0 = 50
    n_1 = 50
    w_0 = 5.
    w_1 = 1.
    z_0 = 0.8
    z_1 = 0.7
    rate_0 = 1.0
    rate_1 = 1.0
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
    b = 5
    utility_type = 'beta-fairness'
    epsilon = 1e-6
    c_type = 'linear'  # Among 'linear', 'square', 'cubic' and 'exponential'
    c_coeff = 0.01
    b_star = compute_b_star(ws, ss, b, utility_type, beta, c_type, c_coeff, epsilon, xtol, maxiter, brute_margin)
    alpha, utility, hs = solve_optimization_problem_elastic(ws, ss, b_star, b, utility_type, c_type, c_coeff, beta=beta,
                                                            w_norm=w_norm, epsilon=epsilon)
    hs_baseline = np.array([0. for _ in range(0, n_0 + n_1 + 1)])
    utility_baseline = sum([uf.BetaFairnessUtilityFunction.compute_u_(ws[i], hs_baseline[i], beta, epsilon) for i in
                            range(0, len(ws))])
    c = compute_c(c_type, c_coeff, b_star - b)
    obj = utility - c
    obj_baseline = utility_baseline - c
    print('Utility function: {} / beta: {} / alpha: {} / b_star: {} / utility: {} / obj: {} / baseline obj: {} / '
          'extra cache cost: {} / expected cache size: {}'.
          format(utility_type, beta, alpha, b_star, utility, obj, obj_baseline, c, np.sum(hs * ss)))


if __name__ == "__main__":
    solve_problem_workload_1(beta=0., xtol=1e-8, maxiter=1000, brute_margin=20)
    solve_problem_workload_2(beta=0., xtol=1e-8, maxiter=1000, brute_margin=20)
    solve_problem_workload_3(beta=0., xtol=1e-8, maxiter=1000, brute_margin=20)
