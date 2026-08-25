#!/usr/bin/env bash
#SBATCH --job-name=ts_analyze
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail
module load apptainer

IMAGE="${TRANSFER_SINK_IMAGE:-${SCRATCH}/containers/transfer-sink-v2.sif}"
RUN_ROOT="${TRANSFER_SINK_RUN_ROOT:-${SCRATCH}/transfer_sink_mvp}"
REPO="${TRANSFER_SINK_REPO:-${HOME}/Transfer-Sink}"

cd "$REPO"
apptainer exec \
  -B "${SCRATCH}:${SCRATCH}" \
  "$IMAGE" \
  python -m transfer_sink.analyze \
    --run-root "$RUN_ROOT" \
    --output-dir "$RUN_ROOT/analysis"
