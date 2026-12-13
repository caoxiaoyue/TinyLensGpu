#!/usr/bin/env bash
# Run from the repository root. One process per row isolates device high-water marks.
set -euo pipefail
export PYTHONPATH="$PWD:${PYTHONPATH:-}" XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1
case ${1:-gpu} in
  cpu) export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' ;;
  gpu) export JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" ;;
  *) echo 'Expected cpu or gpu' >&2; exit 2 ;;
esac
backend=${1:-gpu}
measure() {
    python benchmarks/adaptive_source_resources.py --platform "$backend" --repeats "${REPEATS:-10}" "$@"
}
for n in 8 32 64 128; do
    for batch in 1 4; do
        measure --grid "$n" --batch "$batch" --estimator block
    done
done
for precision in float32 float64; do
    for strength in 3.7 3700; do
        measure --precision "$precision" --strength "$strength"
        measure --precision "$precision" --strength "$strength" --stride 8 --steps 32
    done
done
measure --estimator overlap
measure --geometry uniform
measure --grid 32 --batch 4
measure --grid 32 --batch 4 --projection 32
