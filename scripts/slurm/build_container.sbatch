#!/usr/bin/env bash
#SBATCH --job-name=ts_build
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#SBATCH --signal=B:TERM@120

set -euo pipefail

REPO="${TRANSFER_SINK_REPO:-${SLURM_SUBMIT_DIR:-${HOME}/Transfer-Sink}}"
cd "$REPO"
bash scripts/build_container.sh
