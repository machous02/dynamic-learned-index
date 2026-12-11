#!/usr/bin/env bash
# Build and install the optional py-dynamic-learned-index Rust crate.
#
# This is NOT required for Python-only runs. It needs a Rust nightly toolchain and
# maturin, and builds the crate from an sdist against the active venv's libtorch.
set -euo pipefail

# Where cargo writes build artifacts. Uses $SCRATCHDIR on a cluster, a local dir otherwise.
export CARGO_TARGET_DIR="${SCRATCHDIR:-$PWD/.cargo-target}/cargo-target"
mkdir -p "$CARGO_TARGET_DIR"

# Crate version to install from PyPI (sdist build).
PYTHON_VERSION="${PY_DLI_VERSION:-0.1.13}"

uv sync

export CC="${CC:-gcc}"
export CXX="${CXX:-g++}"
export LIBTORCH_USE_PYTORCH=1
# Point the linker at the torch shared libs inside the active venv (portable across machines).
LD_LIBRARY_PATH="$(uv run python -c 'import os, torch; print(os.path.join(os.path.dirname(torch.__file__), "lib"))')"
export LD_LIBRARY_PATH
export UV_LINK_MODE=copy

# Install rustup only if not already present.
if ! command -v rustup &>/dev/null; then
    echo "Installing rustup..."
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
    # shellcheck source=/dev/null
    source "$HOME/.cargo/env"
else
    echo "rustup already installed"
fi

# The crate requires Rust nightly.
rustup install nightly
rustup default nightly

uv pip install maturin meson-python meson ninja cython
export MATURIN_BUILD_ARGS="--features measure_time,mix"

uv pip install --force-reinstall --no-binary :all: "py-dynamic-learned-index==${PYTHON_VERSION}" --no-build-isolation

echo "Testing installation"
uv run python -c "import torch; import py_dynamic_learned_index; print('Installation successful!')"
