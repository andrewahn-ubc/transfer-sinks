#!/usr/bin/env bash
set -euo pipefail

SMOKE_ROOT="${TRANSFER_SINK_SMOKE_ROOT:-$(mktemp -d /tmp/transfer_sink_smoke.XXXXXX)}"
CONFIG="configs/transfer_sink_smoke.yaml"
CUDA_ARGS=()
if [[ "${TRANSFER_SINK_REQUIRE_CUDA:-0}" == "1" ]]; then
  CUDA_ARGS=(--require-cuda)
fi

echo "Smoke output: $SMOKE_ROOT"
python -m transfer_sink.cli validate-env --config "$CONFIG" "${CUDA_ARGS[@]}"
python -m transfer_sink.cli train-source \
  --config "$CONFIG" \
  --seed 0 \
  --output-root "$SMOKE_ROOT" \
  --resume auto \
  "${CUDA_ARGS[@]}"

SOURCE_CHECKPOINT="$SMOKE_ROOT/source/seed_0/checkpoints/final.pt"
for CONDITION in scratch carry_all carry_actor_reset_critic; do
  python -m transfer_sink.cli train-target \
    --config "$CONFIG" \
    --seed 0 \
    --condition "$CONDITION" \
    --source-checkpoint "$SOURCE_CHECKPOINT" \
    --output-root "$SMOKE_ROOT" \
    --resume auto \
    "${CUDA_ARGS[@]}"
done

python -m transfer_sink.analyze \
  --run-root "$SMOKE_ROOT" \
  --output-dir "$SMOKE_ROOT/analysis"

echo "WARNING: smoke-run metrics have no scientific meaning."
echo "Smoke run completed: $SMOKE_ROOT"
