"""BUG-5: checkpoint export/import roundtrip.

- export_model -> import_model_from_h5 must restore get_weights() exactly
  (was broken by the 'deghghan' key typo and a missing b_star dataset).
- export_checkpoint (JSON) must not raise on numpy arrays (needs .tolist()).
"""
import json

import numpy as np
import pytest

ARR_TYPES = ['inter-arrival-time', 'zipf', 'arrival-rate']


def _mutate(p):
    """Put non-trivial state in so the roundtrip actually tests something."""
    p._alpha = 0.37
    p._b_star = 7.5
    p._hs[1] = 0.42
    p._rs[1] = 0.11
    p._ts[2] = 1.234
    p._ks[3] = 0.005


@pytest.mark.parametrize('arr', ARR_TYPES)
def test_h5_roundtrip(make_policy, tmp_path, arr):
    p1 = make_policy(arrival_stats_type=arr)
    _mutate(p1)
    h5 = str(tmp_path / f'model_{arr}.h5')
    p1.export_model(h5)

    p2 = make_policy(arrival_stats_type=arr)
    p2.import_model_from_h5(h5)

    w1, w2 = p1.get_weights(), p2.get_weights()
    # arrays: ws, ss, hs, rs, ts, ks
    for k in range(6):
        assert np.allclose(np.asarray(w1[k], float), np.asarray(w2[k], float)), \
            f'{arr}: weight index {k} mismatch'
    # scalars: b, b_star, alpha
    for k in (6, 7, 8):
        assert np.isclose(float(w1[k]), float(w2[k])), f'{arr}: scalar index {k} mismatch'


@pytest.mark.parametrize('arr', ARR_TYPES)
def test_checkpoint_json_serializable(make_policy, tmp_path, arr):
    p = make_policy(arrival_stats_type=arr)
    _mutate(p)
    js = str(tmp_path / f'ckpt_{arr}.json')
    p.export_checkpoint(js)  # must not raise TypeError on numpy arrays
    with open(js) as f:
        data = json.load(f)
    assert 'alpha' in data and 'b_star' in data
