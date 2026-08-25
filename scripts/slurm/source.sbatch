#!/usr/bin/env bash
#SBATCH --job-name=ts_source
#SBATCH --array=0-2
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --gpus=a100_1g.5gb:1
#SBATCH --output=%x-%A_%a.out
#SBATCH --error=%x-%A_%a.err

set -euo pipefail
module load apptainer

SEEDS=(0 1 2)
SEED="${SEEDS[$SLURM_ARRAY_TASK_ID]}"
IMAGE="${TRANSFER_SINK_IMAGE:-${SCRATCH}/containers/transfer-sink-v2.sif}"
RUN_ROOT="${TRANSFER_SINK_RUN_ROOT:-${SCRATCH}/transfer_sink_mvp}"
REPO="${TRANSFER_SINK_REPO:-${HOME}/Transfer-Sink}"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export WANDB_MODE=disabled
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa

cd "$REPO"
nvidia-smi
apptainer exec --nv \
  -B "${SCRATCH}:${SCRATCH}" \
  "$IMAGE" \
  python -m transfer_sink.cli train-source \
    --config configs/transfer_sink_mvp.yaml \
    --seed "$SEED" \
    --output-root "$RUN_ROOT" \
    --resume auto \
    --require-cuda
