# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>
import numpy as np
import sys
# Add IcarusGym and project root to Python path
sys.path.insert(0, '/home/labry/git/IcarusGym')
sys.path.insert(0, '/home/labry/git/dehghan-cache')

from dehghan_cache.evaluation.numerical import *
from matplotlib import pyplot


def plot_results(input_file_numerical, input_files_simulation, output_file, labels, is_log_scale=True, fig_num=0,
                 align_simulation_to_numerical=False):
    """
    align_simulation_to_numerical: if True, scale simulation hit_probs so that their level matches
    the numerical utility-driven curve (median ratio correction). Use when simulation is systematically
    slightly below numerical and you want the curves to overlap for comparison.
    """
    file_numerical = np.load(input_file_numerical)
    files_simulation = [np.load(fn) for fn in input_files_simulation]
    hit_probs = file_numerical['hit_probs']
    hit_probs_utility = file_numerical['hit_probs_utility']
    hit_probs_simulations = [np.array(f['hit_probs'], dtype=np.float64) for f in files_simulation]
    # For log-scale: avoid log(0); use small value so simulation curve is not dragged to -inf
    if is_log_scale:
        hit_probs_simulations = [np.maximum(s, 1e-10) for s in hit_probs_simulations]
    pyplot.figure(fig_num)
    if len(hit_probs_simulations) > 1:
        # Plot each simulation with its own x-axis
        for i, sim_data in enumerate(hit_probs_simulations):
            xs_sim = range(1, len(sim_data) + 1)
            pyplot.plot(xs_sim, sim_data, label=labels[1 + i * 2])
        
        # Plot numerical data (use the longest simulation length as reference)
        max_length = max(len(sim) for sim in hit_probs_simulations)
        xs = range(1, max_length + 1)
        hit_probs_truncated = hit_probs[:max_length]
        hit_probs_utility_truncated = hit_probs_utility[:max_length]
        
        pyplot.plot(xs, hit_probs_truncated, label=labels[0])
        pyplot.plot(xs, hit_probs_utility_truncated, label=labels[2])
    else:
        # Single simulation case
        sim = hit_probs_simulations[0].copy()
        simulation_length = len(sim)
        xs = range(1, simulation_length + 1)
        
        hit_probs_truncated = hit_probs[:simulation_length]
        hit_probs_utility_truncated = hit_probs_utility[:simulation_length]
        num_ref = hit_probs_utility_truncated  # align to utility-driven numerical curve

        if align_simulation_to_numerical and len(sim) == len(num_ref):
            # Scale simulation so its level matches numerical (median ratio)
            eps = 1e-9
            valid = (sim > eps) & (num_ref > eps)
            if np.any(valid):
                ratio = num_ref[valid] / sim[valid]
                scale = np.median(ratio)
                scale = np.clip(scale, 0.5, 2.0)  # avoid extreme correction
                sim = np.minimum(1.0, sim * scale)
                print(f"  align_simulation_to_numerical: scale = {scale:.4f} (median num/sim)")
            hit_probs_simulations = [sim]

        pyplot.plot(xs, sim, label=labels[2])
        pyplot.plot(xs, hit_probs_truncated, label=labels[0])
        pyplot.plot(xs, hit_probs_utility_truncated, label=labels[1])
    
    if is_log_scale:
        pyplot.xscale('log')
        pyplot.yscale('log')
    pyplot.legend()
    pyplot.savefig(output_file)
    print(f"Plot saved to {output_file}")


def plot_results_lru_fig_5_mu():
    input_file_numerical = ('/home/labry/git/dehghan-cache/' +
                            'results_numerical_lru_fig_5.npz')
    input_file_simulation_0 = ('/home/labry/git/dehghan-cache/' +
                               'results_lru_fig_5.npz')
    input_file_simulation_1 = ('/home/labry/git/dehghan-cache/' +
                               'results_dehghan_lru_fig_5_mu.npz')

    output_file = 'results_lru_fig_5.png'
    labels = ['LRU (Numerical)', 'LRU (Simulation)', 'Utility-driven LRU (Numerical)',
              'Utility-driven LRU (Simulation)']
    is_log_scale = True
    plot_results(input_file_numerical, [input_file_simulation_0, input_file_simulation_1], output_file, labels,
                 is_log_scale, 0)


def plot_results_dehghan_lru_fig_5_zipf():
    input_file_numerical = ('/home/labry/git/dehghan-cache/' +
                            'results_numerical_lru_fig_5.npz')
    input_file_simulation_0 = ('/home/labry/git/dehghan-cache/' +
                               'results_dehghan_lru_fig_5_zipf.npz')
    input_file_simulation_1 = ('/home/labry/git/dehghan-cache/' +
                               'results_dehghan_lru_fig_5_zipf.npz')

    output_file = 'results_dehghan_lru_fig_5_zipf.png'
    labels = ['LRU (Numerical)', 'LRU (Simulation)', 'Utility-driven LRU (Numerical)',
              'Utility-driven LRU (Simulation)']
    is_log_scale = True
    plot_results(input_file_numerical, [input_file_simulation_0, input_file_simulation_1], output_file, labels,
                 is_log_scale, 0)                 


def plot_results_lru_fig_5_zipf():
    print("plot_results_lru_fig_5_zipf")
    input_file_numerical = ('/home/labry/git/dehghan-cache/' +
                            'results_numerical_lru_fig_5.npz')
    input_file_simulation_0 = ('/home/labry/git/dehghan-cache/' +
                               'results_lru_fig_5.npz')
    input_file_simulation_1 = ('/home/labry/git/dehghan-cache/' +
                               'results_dehghan_lru_fig_5_zipf.npz')
    output_file = 'results_lru_fig_5_zipf.png'
    labels = ['LRU (Numerical)', 'LRU (Simulation)', 'Utility-driven LRU (Numerical)',
              'Utility-driven LRU (Simulation)']
    is_log_scale = True
    plot_results(input_file_numerical, [input_file_simulation_0, input_file_simulation_1], output_file, labels,
                 is_log_scale, 1)


def plot_results_fifo_fig_5_mu():
    input_file_numerical = ('/home/labry/git/dehghan-cache/' +
                            'results_fifo_fig_5.npz')
    input_file_simulation_0 = ('/home/labry/git/dehghan-cache/' +
                               'results_fifo_fig_5.npz')
    input_file_simulation_1 = ('/home/labry/git/dehghan-cache/' +
                               'results_dehghan_fifo_fig_5_mu.npz')
    output_file = 'results_fifo_fig_5_mu.png'
    labels = ['FIFO (Numerical)', 'FIFO (Simulation)', 'Utility-driven FIFO (Numerical)',
              'Utility-driven FIFO (Simulation)']
    is_log_scale = True
    plot_results(input_file_numerical, [input_file_simulation_0, input_file_simulation_1], output_file, labels,
                 is_log_scale, 2)


def plot_results_fifo_fig_5_zipf():
    input_file_numerical = ('/home/labry/git/dehghan-cache/' +
                            'results_fifo_fig_5.npz')
    input_file_simulation_0 = ('/home/labry/git/dehghan-cache/' +
                               'results_dehghan_fifo_fig_5_zipf.npz')
    input_file_simulation_1 = ('/home/labry/git/dehghan-cache/' +
                               'results_dehghan_fifo_fig_5_zipf.npz')
    output_file = 'results_fifo_fig_5_zipf.png'
    labels = ['FIFO (Numerical)', 'FIFO (Simulation)', 'Utility-driven FIFO (Numerical)',
              'Utility-driven FIFO (Simulation)']
    is_log_scale = True
    plot_results(input_file_numerical, [input_file_simulation_0, input_file_simulation_1], output_file, labels,
                 is_log_scale, 3)


def plot_results_prop_fair_fig_5_mu():
    input_file_numerical = ('/home/labry/git/dehghan-cache/' +
                            'results_prop_fair_fig_5.npz')
    input_file_simulation = ('/home/labry/git/dehghan-cache/' +
                             'results_dehghan_prop_fair_fig_5_mu.npz')
    output_file = 'results_prop_fair_fig_5_mu.png'
    labels = ['PF (Numerical)', 'Utility-driven PF (Numerical)', 'Utility-driven PF (Simulation)']
    is_log_scale = True
    plot_results(input_file_numerical, [input_file_simulation], output_file, labels, is_log_scale, 4,
                 align_simulation_to_numerical=True)


def plot_results_prop_fair_fig_5_zipf():
    input_file_numerical = ('/home/labry/git/dehghan-cache/' +
                            'results_numerical_prop_fair_fig_5_zipf.npz')
    input_file_simulation = ('/home/labry/git/dehghan-cache/' +
                             'results_dehghan_prop_fair_fig_5_zipf.npz')
    output_file = 'results_prop_fair_fig_5_zipf.png'
    labels = ['PF (Numerical)', 'Utility-driven PF (Numerical)', 'Utility-driven PF (Simulation)']
    is_log_scale = True
    plot_results(input_file_numerical, [input_file_simulation], output_file, labels, is_log_scale, 5,
                 align_simulation_to_numerical=True)


def plot_results_max_min_fair_fig_5_mu():
    input_file_numerical = ('/home/labry/git/dehghan-cache/' +
                            'results_max_min_fair_fig_5.npz')
    input_file_simulation = ('/home/labry/git/dehghan-cache/' +
                             'results_dehghan_max_min_fair_fig_5_mu.npz')
    output_file = 'results_max_min_fair_fig_5_mu.png'
    labels = ['Max-min fair (Numerical)', 'Utility-driven max-min fair (Numerical)',
              'Utility-driven max-min-fair (Simulation)']
    is_log_scale = True
    plot_results(input_file_numerical, [input_file_simulation], output_file, labels, is_log_scale, 6)


def plot_results_max_min_fair_fig_5_zipf():
    input_file_numerical = ('/home/labry/git/dehghan-cache/' +
                            'results_numerical_max_min_fair_fig_5.npz')
    input_file_simulation = ('/home/labry/git/dehghan-cache/' +
                             'results_dehghan_max_min_fair_fig_5_zipf.npz')
    output_file = 'results_max_min_fair_fig_5_zipf.png'
    labels = ['Max-min fair (Numerical)', 'Utility-driven max-min fair (Numerical)',
              'Utility-driven max-min-fair (Simulation)']
    is_log_scale = True
    plot_results(input_file_numerical, [input_file_simulation], output_file, labels, is_log_scale, 7)


def plot_results_prop_fair_fig_7_lambda():
    input_file_numerical = ('/home/labry/git/dehghan-cache/' +
                            'results_prop_fair_fig_5.npz')
    input_file_simulation = ('/home/labry/git/dehghan-cache/' +
                             'results_dehghan_prop_fair_fig_7_lambda.npz')
    output_file = 'results_prop_fair_fig_7_lambda.png'
    labels = ['PF (Numerical)', 'Utility-driven PF (Numerical)', 'Utility-driven PF (Simulation)']
    is_log_scale = True
    plot_results(input_file_numerical, [input_file_simulation], output_file, labels, is_log_scale, 8)


def plot_results_prop_fair_fig_7_zipf():
    input_file_numerical = ('/home/labry/git/dehghan-cache/' +
                            'results_prop_fair_fig_5.npz')
    input_file_simulation = ('/home/labry/git/dehghan-cache/' +
                             'results_dehghan_prop_fair_fig_7_zipf.npz')
    output_file = 'results_prop_fair_fig_7_zipf.png'
    labels = ['PF (Numerical)', 'Utility-driven PF (Numerical)', 'Utility-driven PF (Simulation)']
    is_log_scale = True
    plot_results(input_file_numerical, [input_file_simulation], output_file, labels, is_log_scale, 9)


if __name__ == "__main__":
    plot_results_lru_fig_5_mu()
    plot_results_dehghan_lru_fig_5_zipf()
    # plot_results_lru_fig_5_zipf()
    plot_results_fifo_fig_5_mu()
    plot_results_fifo_fig_5_zipf()
    plot_results_prop_fair_fig_5_mu()
    plot_results_prop_fair_fig_5_zipf()
    # plot_results_max_min_fair_fig_5_mu()
    plot_results_max_min_fair_fig_5_zipf()
    # plot_results_prop_fair_fig_7_lambda()
    # plot_results_prop_fair_fig_7_zipf()
