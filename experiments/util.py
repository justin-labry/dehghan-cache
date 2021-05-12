import numpy as np


def make_repeated_workload_spec(workload_spec: dict) -> tuple:
    repeated_workload_spec = dict()
    r = workload_spec['repeat']
    repeated_workload_spec['contents'] = workload_spec['contents']
    repeated_workload_spec['times'] = [0] + list(np.cumsum(workload_spec['times'] * r))[:-1]
    repeated_workload_spec['weights'] = workload_spec['weights'] * r
    repeated_workload_spec['alphas'] = workload_spec['alphas'] * r
    repeated_workload_spec['betas'] = workload_spec['betas'] * r
    repeated_workload_spec['rates'] = workload_spec['rates'] * r
    repeated_workload_spec['arrival_type'] = workload_spec['arrival_type']
    repeated_workload_spec['ks'] = workload_spec['ks'] * r
    duration_sum = sum(workload_spec['times'] * r)
    arrivals = np.array(workload_spec['times'] * r) * np.array(repeated_workload_spec['rates'])
    arrival_sum = sum(arrivals)
    return repeated_workload_spec, duration_sum, arrival_sum
