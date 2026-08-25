#!/usr/bin/env bash
#SBATCH --job-name=ts_benchmark
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --gpus=a100_1g.5gb:1
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail
module load apptainer

IMAGE="${TRANSFER_SINK_IMAGE:-${SCRATCH}/containers/transfer-sink-v2.sif}"
RUN_ROOT="${TRANSFER_SINK_BENCHMARK_ROOT:-${SCRATCH}/transfer_sink_benchmark}"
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
    --seed 0 \
    --output-root "$RUN_ROOT" \
    --total-steps 100000 \
    --resume auto \
    --require-cuda

echo "Benchmark summary: $RUN_ROOT/source/seed_0/runtime_summary.json"
