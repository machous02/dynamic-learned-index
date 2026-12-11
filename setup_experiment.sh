set -e

export OMP_NUM_THREADS=$PBS_NUM_PPN
export TMPDIR=/storage/brno2/home/plhis/tmp
export CACHE_DIR=/storage/brno2/home/plhis/cache
mkdir -p $TMPDIR $CACHE_DIR
export UV_CACHE_DIR="$CACHE_DIR"  # for uv
export MPLCONFIGDIR="$CACHE_DIR"  # for matplotlib

curl -LsSf https://astral.sh/uv/install.sh | sh
source "${HOME}/.local/bin/env"

