#!/bin/sh
set -eu
cd "$(dirname "$0")"
export MPLCONFIGDIR="$PWD/.cache/mpl" XDG_CACHE_HOME="$PWD/.cache" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XRAY_LOCAL=1
exec .venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8502
