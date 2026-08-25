#!/usr/bin/env bash
set -euo pipefail

module load apptainer

: "${SCRATCH:?SCRATCH must point to your Alliance scratch directory}"

export APPTAINER_CACHEDIR="${SCRATCH}/.apptainer/cache"
export APPTAINER_TMPDIR="${SCRATCH}/.apptainer/tmp"
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR" "${SCRATCH}/containers"

IMAGE="${TRANSFER_SINK_IMAGE:-${SCRATCH}/containers/transfer-sink-v2.sif}"
APPTAINER_BIND="" apptainer build "$IMAGE" apptainer/transfer_sink.def

apptainer exec "$IMAGE" python -m pytest -q
apptainer exec "$IMAGE" \
  python -m transfer_sink.cli validate-env \
    --config configs/transfer_sink_smoke.yaml

echo "Built and CPU-validated $IMAGE"
