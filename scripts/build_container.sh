#!/usr/bin/env bash
set -euo pipefail

module load apptainer

: "${SCRATCH:?SCRATCH must point to your Alliance scratch directory}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export APPTAINER_CACHEDIR="${SCRATCH}/.apptainer/cache"
export APPTAINER_TMPDIR="${SCRATCH}/.apptainer/tmp"
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR" "${SCRATCH}/containers"

IMAGE="${TRANSFER_SINK_IMAGE:-${SCRATCH}/containers/transfer-sink-v2.sif}"
BUILD_ID="${SLURM_JOB_ID:-$$}"
PARTIAL_IMAGE="${IMAGE}.partial-${BUILD_ID}"

cleanup() {
  rm -f -- "$PARTIAL_IMAGE"
}
trap cleanup EXIT INT TERM

echo "[$(date --iso-8601=seconds)] Building $IMAGE"
echo "Apptainer cache: $APPTAINER_CACHEDIR"
echo "Apptainer temp:  $APPTAINER_TMPDIR"
APPTAINER_BIND="" apptainer build "$PARTIAL_IMAGE" apptainer/transfer_sink.def

echo "[$(date --iso-8601=seconds)] Running tests in the candidate image"
apptainer exec "$PARTIAL_IMAGE" python -m pytest -q
apptainer exec "$PARTIAL_IMAGE" \
  python -m transfer_sink.cli validate-env \
    --config configs/transfer_sink_smoke.yaml

mv -f -- "$PARTIAL_IMAGE" "$IMAGE"
trap - EXIT INT TERM
echo "[$(date --iso-8601=seconds)] Built and CPU-validated $IMAGE"
