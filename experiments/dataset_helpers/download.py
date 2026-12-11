from __future__ import annotations

import time
from typing import TYPE_CHECKING

import requests

if TYPE_CHECKING:
    from pathlib import Path


def download_file(url: str, dest: Path, label: str, max_retries: int = 10) -> None:
    """Download url to dest with resume-on-failure support."""
    dest.parent.mkdir(parents=True, exist_ok=True)

    for attempt in range(1, max_retries + 1):
        offset = dest.stat().st_size if dest.exists() else 0

        headers = {'Range': f'bytes={offset}-'} if offset else {}
        try:
            r = requests.get(url, headers=headers, stream=True, timeout=60)
            if offset and r.status_code == 416:  # noqa: PLR2004
                # Server says range not satisfiable — file already complete
                print(f'\r  {label}: already fully downloaded.')
                return
            r.raise_for_status()

            total = offset + int(r.headers.get('content-length', 0))
            received = offset

            mode = 'ab' if offset else 'wb'
            with dest.open(mode) as f:
                for chunk in r.iter_content(chunk_size=16 * 1024 * 1024):
                    f.write(chunk)
                    received += len(chunk)
                    if total:
                        print(f'\r  {received / 1e6:.1f} / {total / 1e6:.1f} MB', end='', flush=True)

            print(f'\r  Saved {received / 1e6:.1f} MB to {dest}')
            return  # noqa: TRY300

        except (requests.exceptions.ChunkedEncodingError, requests.exceptions.ConnectionError) as e:
            print(f'\n  Connection error on attempt {attempt}/{max_retries}: {e}')
            if attempt < max_retries:
                wait = 5 * attempt
                print(f'  Resuming in {wait}s...')
                time.sleep(wait)
            else:
                raise
