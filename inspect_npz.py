#!/usr/bin/env python
import sys
import os
import numpy as np


def inspect_npz(path: str) -> None:
    if not os.path.isfile(path):
        print(f"[ERROR] File not found: {path}")
        return

    try:
        data = np.load(path)
    except Exception as e:
        print(f"[ERROR] Failed to load npz: {e}")
        return

    print(f"=== NPZ file: {path} ===")
    keys = list(data.keys())
    print(f"keys: {keys}")
    print()

    for k in keys:
        arr = data[k]
        print(f"[{k}] shape={arr.shape}, dtype={arr.dtype}")
        # 앞 10개까지만 출력 (1D/2D 모두 대응)
        flat = arr.ravel()
        n_show = min(10, flat.size)
        print(f"  first {n_show} values: {flat[:n_show]}")
        print()


def main():
    # 기본 파일 이름
    default_path = "results_dehghan_prop_fair_fig_5_zipf_1000_900.npz"

    if len(sys.argv) >= 2:
        path = sys.argv[1]
    else:
        path = default_path

    inspect_npz(path)


if __name__ == "__main__":
    main()