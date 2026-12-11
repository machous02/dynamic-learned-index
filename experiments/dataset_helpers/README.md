# Dataset Helpers

Scripts that download and prepare datasets into the format expected by the experiment framework. All files are saved under `data/<dataset>/` relative to the project root.

Each script is self-contained and can be run directly:

```shell
uv run python experiments/dataset_helpers/<script>.py
```

All scripts support **resuming interrupted downloads** — if a download is cut off, re-running picks up from where it stopped.

## Scripts

### `laion_300k.py`

Downloads the LAION 300K base vectors (~461 MB) from HuggingFace into `data/laion_300k/`.

The file is already in HDF5 format with the correct structure — no conversion step needed. Queries are provided separately (see the main README).

### `deep1b.py`

Full pipeline for the DEEP1B 10M dataset. Saves output to `data/deep1b/`.

Steps:
1. Download queries (`query.public.10K.fbin`) from Yandex Cloud
2. Download and extract ground truth zip from GitHub (`gt.zip` → `*.ivecs`)
3. Download 10M base vectors via HTTP Range request from Yandex Cloud (~3.84 GB)
4. Convert queries `.fbin` → `deep10M_queries.h5`
5. Convert ground truth `.ivecs` → `deep10M_gt.h5`
6. Verify output shapes
7. Remove intermediate files (`.fbin`, `.ivecs`)

Output files: `deep10M_base.h5`, `deep10M_queries.h5`, `deep10M_gt.h5`

### `vibe_imagenet.py`

Full pipeline for the VIBE ImageNet dataset (~4.2 GB). Saves output to `data/vibe_imagenet/`.

Steps:
1. Download `imagenet-align-640-normalized.hdf5` from HuggingFace
2. Inspect source file structure
3. Convert `train` → `imagenet_base.h5`
4. Convert `test` → `imagenet_queries.h5`
5. Convert `neighbors` → `imagenet_gt.h5`
6. Verify output dtypes
7. Remove source file

Output files: `imagenet_base.h5`, `imagenet_queries.h5`, `imagenet_gt.h5`

### `vibe_llama.py`

Full pipeline for the VIBE LLaMA dataset (~370 MB). Saves output to `data/vibe_llama/`.

Same steps as `vibe_imagenet.py`.

Output files: `llama_base.h5`, `llama_queries.h5`, `llama_gt.h5`

## Shared utility

### `download.py`

Provides `download_file(url, dest, label)` — a streaming downloader with automatic resume and retry on connection failure (up to 10 attempts with increasing backoff). Used by all vibe and laion helpers.
