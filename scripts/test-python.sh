#!/bin/sh
# Test the installed extension for each CPython ABI without changing .venv.
set -eu
cd "$(dirname "$0")/.."

export CUDA_VISIBLE_DEVICES=""
unset PYTHONPATH
for version in 3.13 3.14 3.15; do
    echo "Testing CPython $version"
    uv run --isolated --locked --no-editable --extra numpy --python "$version" \
        python -I -m unittest discover -s tests
done
