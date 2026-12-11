from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING

import h5py
import numpy as np
import requests

if TYPE_CHECKING:
    import numpy.typing as npt

ROOT_FOLDER = Path(__file__).parents[2] / 'data' / 'deep1b'

DIM = 96
N = 10_000_000
HEADER_BYTES = 8
DATA_BYTES = N * DIM * 4  # 3.84 GB

BASE_URL = 'https://storage.yandexcloud.net/yandex-research/ann-datasets/DEEP/base.1B.fbin'
QUERIES_URL = 'https://storage.yandexcloud.net/yandex-research/ann-datasets/DEEP/query.public.10K.fbin'
GT_ZIP_URL = 'https://github.com/matsui528/deep1b_gt/releases/download/v0.1.0/gt.zip'

QUERIES_PATH = ROOT_FOLDER / 'query.public.10K.fbin'
GT_PATH = ROOT_FOLDER / 'deep10M_groundtruth.ivecs'

OUT_BASE = ROOT_FOLDER / 'deep10M_base.h5'
OUT_QUERIES = ROOT_FOLDER / 'deep10M_queries.h5'
OUT_GT = ROOT_FOLDER / 'deep10M_gt.h5'


def _stream_download(url: str, dest: Path, label: str) -> None:
    print(f'  Downloading {label} from {url}')
    r = requests.get(url, stream=True, timeout=3600)
    r.raise_for_status()
    total = int(r.headers.get('content-length', 0))
    received = 0
    with dest.open('wb') as f:
        for chunk in r.iter_content(chunk_size=16 * 1024 * 1024):
            f.write(chunk)
            received += len(chunk)
            if total:
                print(f'\r  {received / 1e6:.1f} / {total / 1e6:.1f} MB', end='', flush=True)
    print(f'\r  Saved {received / 1e6:.1f} MB to {dest}')


def read_fbin(path: Path) -> npt.NDArray[np.float32]:
    print(f'  Reading fbin file: {path}')
    with path.open('rb') as f:
        n, d = np.frombuffer(f.read(8), dtype=np.uint32)
        data = np.frombuffer(f.read(), dtype=np.float32).reshape(int(n), int(d)).copy()
    print(f'  Read {data.shape} {data.dtype}')
    return data


def read_ivecs(path: Path) -> npt.NDArray[np.int32]:
    print(f'  Reading ivecs file: {path}')
    with path.open('rb') as f:
        data = np.fromfile(f, dtype=np.int32)
    dim = data[0]
    n = len(data) // (1 + dim)
    data = data.reshape(n, 1 + dim)[:, 1:].copy()
    print(f'  Read {data.shape} {data.dtype}')
    return data


def download_queries() -> None:
    print('\n[1/5] Downloading queries (~4 MB)...')
    if QUERIES_PATH.exists():
        print(f'  Already exists: {QUERIES_PATH}, skipping.')
        return
    ROOT_FOLDER.mkdir(parents=True, exist_ok=True)
    _stream_download(QUERIES_URL, QUERIES_PATH, 'queries')


def download_gt() -> None:
    print('\n[2/5] Downloading ground truth zip...')
    if GT_PATH.exists():
        print(f'  Already exists: {GT_PATH}, skipping.')
        return
    ROOT_FOLDER.mkdir(parents=True, exist_ok=True)
    print(f'  Fetching {GT_ZIP_URL}')
    r = requests.get(GT_ZIP_URL, stream=True, timeout=3600)
    r.raise_for_status()
    data = b''.join(r.iter_content(chunk_size=4 * 1024 * 1024))
    print(f'  Downloaded {len(data) / 1e6:.1f} MB, extracting...')
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        zf.extractall(ROOT_FOLDER)
    if not GT_PATH.exists():
        msg = f'Expected {GT_PATH} after extraction but it was not found.'
        raise FileNotFoundError(msg)
    print(f'  Extracted to {ROOT_FOLDER}')


def download_base() -> None:
    print('\n[3/5] Downloading 10M base vectors (~3.84 GB) via Range request...')
    if OUT_BASE.exists():
        print(f'  Already exists: {OUT_BASE}, skipping.')
        return
    headers = {'Range': f'bytes={HEADER_BYTES}-{HEADER_BYTES + DATA_BYTES - 1}'}
    r = requests.get(BASE_URL, headers=headers, stream=True, timeout=3600)
    r.raise_for_status()

    raw = bytearray()
    for chunk in r.iter_content(chunk_size=64 * 1024 * 1024):
        raw += chunk
        print(f'\r  {len(raw) / 1e9:.2f} / {DATA_BYTES / 1e9:.2f} GB', end='', flush=True)
    print()

    X = np.frombuffer(raw, dtype=np.float32).reshape(N, DIM)
    print(f'  Parsed array: {X.shape}, {X.dtype}')
    print(f'  Saving to {OUT_BASE}...')
    with h5py.File(OUT_BASE, 'w') as f:
        f.create_dataset('emb', data=X)
    print(f'  Saved {OUT_BASE}')


def convert_queries() -> None:
    print('\n[4/5] Converting queries...')
    if OUT_QUERIES.exists():
        print(f'  Already exists: {OUT_QUERIES}, skipping.')
        return
    Q = read_fbin(QUERIES_PATH)
    print(f'  Saving to {OUT_QUERIES}...')
    with h5py.File(OUT_QUERIES, 'w') as f:
        f.create_dataset('emb', data=Q)
    print(f'  Saved {OUT_QUERIES}')


def convert_gt() -> None:
    print('\n[5/5] Converting ground truth...')
    if OUT_GT.exists():
        print(f'  Already exists: {OUT_GT}, skipping.')
        return
    GT = read_ivecs(GT_PATH)
    print(f'  Saving to {OUT_GT}...')
    with h5py.File(OUT_GT, 'w') as f:
        f.create_dataset('knns', data=GT)
    print(f'  Saved {OUT_GT}')


def verify() -> None:
    print('\nVerifying output files...')
    checks = [
        (OUT_BASE, 'emb', (10_000_000, 96)),
        (OUT_QUERIES, 'emb', (10_000, 96)),
        (OUT_GT, 'knns', (10_000, 100)),
    ]
    all_ok = True
    for path, key, expected in checks:
        with h5py.File(path) as f:
            d = f[key]
            ok = d.shape == expected
            status = 'OK' if ok else 'MISMATCH'
            print(f'  {path}: shape={d.shape}, dtype={d.dtype}, expected={expected} → {status}')
            all_ok = all_ok and ok

    if all_ok:
        print('\nAll files verified successfully.')
    else:
        msg = '\nOne or more files failed verification. Please check the above output for details.'
        raise RuntimeError(msg)


def cleanup() -> None:
    print('\nCleaning up intermediate files...')
    to_remove = [QUERIES_PATH] + list(ROOT_FOLDER.glob('*.ivecs'))  # noqa: RUF005
    for path in to_remove:
        if path.exists():
            path.unlink()
            print(f'  Removed {path.name}')


if __name__ == '__main__':
    download_queries()
    download_gt()
    download_base()
    convert_queries()
    convert_gt()
    verify()
    cleanup()
