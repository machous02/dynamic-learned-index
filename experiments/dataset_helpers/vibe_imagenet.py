from pathlib import Path

import h5py
import numpy as np
from download import download_file

ROOT_PATH = Path(__file__).parents[2] / 'data' / 'vibe_imagenet'

SOURCE_URL = 'https://huggingface.co/datasets/vector-index-bench/vibe/resolve/main/imagenet-align-640-normalized.hdf5'

IN_PATH = ROOT_PATH / 'imagenet-align-640-normalized.hdf5'
OUT_BASE = ROOT_PATH / 'imagenet_base.h5'
OUT_QUERIES = ROOT_PATH / 'imagenet_queries.h5'
OUT_GT = ROOT_PATH / 'imagenet_gt.h5'


def download_source() -> None:
    print('\n[1/5] Downloading source file...')
    print(f'  Fetching {SOURCE_URL}')
    download_file(SOURCE_URL, IN_PATH, 'imagenet source')


def inspect() -> None:
    print('\n[2/5] Inspecting source file...')
    with h5py.File(IN_PATH, 'r') as f:
        print(f'  Attributes: { {k: v for k, v in f.attrs.items()} }')  # noqa: C416
        for key in f.keys():  # noqa: SIM118
            d = f[key]
            print(f'  [{key}]: shape={d.shape}, dtype={d.dtype}')


def convert_base() -> None:
    print('\n[3/5] Converting base vectors (train → emb)...')
    if OUT_BASE.exists():
        print(f'  Already exists: {OUT_BASE}, skipping.')
        return
    with h5py.File(IN_PATH, 'r') as f:
        X = f['train'][:]
    print(f'  Loaded X: {X.shape}, {X.dtype}')

    X = X.astype(np.float32)
    print(f'  Cast to: {X.dtype}')

    with h5py.File(OUT_BASE, 'w') as f:
        f.create_dataset('emb', data=X)
    print(f'  Saved {OUT_BASE}')


def convert_queries() -> None:
    print('\n[4/5] Converting queries (test → emb)...')
    if OUT_QUERIES.exists():
        print(f'  Already exists: {OUT_QUERIES}, skipping.')
        return
    with h5py.File(IN_PATH, 'r') as f:
        Q = f['test'][:]
    print(f'  Loaded Q: {Q.shape}, {Q.dtype}')

    Q = Q.astype(np.float32)
    print(f'  Cast to: {Q.dtype}')

    with h5py.File(OUT_QUERIES, 'w') as f:
        f.create_dataset('emb', data=Q)
    print(f'  Saved {OUT_QUERIES}')


def convert_gt() -> None:
    print('\n[5/5] Converting ground truth (neighbors → knns)...')
    if OUT_GT.exists():
        print(f'  Already exists: {OUT_GT}, skipping.')
        return
    with h5py.File(IN_PATH, 'r') as f:
        GT = f['neighbors'][:]
    print(f'  Loaded GT: {GT.shape}, {GT.dtype}')

    GT = GT.astype(np.int32)
    print(f'  Cast to: {GT.dtype}')

    with h5py.File(OUT_GT, 'w') as f:
        f.create_dataset('knns', data=GT)
    print(f'  Saved {OUT_GT}')


def verify() -> None:
    print('\nVerifying output files...')
    checks = [
        (OUT_BASE, 'emb', np.float32),
        (OUT_QUERIES, 'emb', np.float32),
        (OUT_GT, 'knns', np.int32),
    ]
    all_ok = True
    for path, key, expected_dtype in checks:
        with h5py.File(path) as f:
            d = f[key]
            ok = d.dtype == expected_dtype
            status = 'OK' if ok else 'MISMATCH'
            print(f'  {path}: shape={d.shape}, dtype={d.dtype} → {status}')
            all_ok = all_ok and ok

    if all_ok:
        print('\nAll files verified successfully.')
    else:
        msg = '\nOne or more files failed verification. Please check the output above for details.'
        raise RuntimeError(msg)


def cleanup() -> None:
    print('\nCleaning up intermediate files...')
    if IN_PATH.exists():
        IN_PATH.unlink()
        print(f'  Removed {IN_PATH.name}')


if __name__ == '__main__':
    download_source()
    inspect()
    convert_base()
    convert_queries()
    convert_gt()
    verify()
    cleanup()
