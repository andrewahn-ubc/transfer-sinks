#!/usr/bin/env bash
#SBATCH --job-name=ts_target
#SBATCH --array=0-8
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --gpus=a100_1g.5gb:1
#SBATCH --output=%x-%A_%a.out
#SBATCH --error=%x-%A_%a.err

set -euo pipefail
module load apptainer

SEEDS=(0 1 2)
CONDITIONS=(scratch carry_all carry_actor_reset_critic)
SEED_INDEX=$((SLURM_ARRAY_TASK_ID / 3))
CONDITION_INDEX=$((SLURM_ARRAY_TASK_ID % 3))
SEED="${SEEDS[$SEED_INDEX]}"
CONDITION="${CONDITIONS[$CONDITION_INDEX]}"

IMAGE="${TRANSFER_SINK_IMAGE:-${SCRATCH}/containers/transfer-sink-v2.sif}"
RUN_ROOT="${TRANSFER_SINK_RUN_ROOT:-${SCRATCH}/transfer_sink_mvp}"
REPO="${TRANSFER_SINK_REPO:-${HOME}/Transfer-Sink}"
SOURCE_CHECKPOINT="${RUN_ROOT}/source/seed_${SEED}/checkpoints/final.pt"

if [[ ! -f "$SOURCE_CHECKPOINT" ]]; then
  echo "Missing source checkpoint: $SOURCE_CHECKPOINT" >&2
  exit 2
fi

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export WANDB_MODE=disabled
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa

cd "$REPO"
apptainer exec --nv \
  -B "${SCRATCH}:${SCRATCH}" \
  "$IMAGE" \
  python -m transfer_sink.cli train-target \
    --config configs/transfer_sink_mvp.yaml \
    --seed "$SEED" \
    --condition "$CONDITION" \
    --source-checkpoint "$SOURCE_CHECKPOINT" \
    --output-root "$RUN_ROOT" \
    --resume auto \
    --require-cuda
