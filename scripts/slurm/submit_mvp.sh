#!/usr/bin/env bash
set -euo pipefail

: "${ALLIANCE_ACCOUNT:?Set ALLIANCE_ACCOUNT to your real account, for example def-yourpi}"

SOURCE_JOB_ID=$(sbatch --parsable \
  --account="$ALLIANCE_ACCOUNT" \
  --array=0 \
  scripts/slurm/source.sbatch)
echo "Submitted seed-0 source: $SOURCE_JOB_ID"

TARGET_JOB_ID=$(sbatch --parsable \
  --account="$ALLIANCE_ACCOUNT" \
  --array=0-2 \
  --dependency="afterok:${SOURCE_JOB_ID}" \
  scripts/slurm/targets.sbatch)
echo "Submitted seed-0 targets: $TARGET_JOB_ID"

ANALYZE_JOB_ID=$(sbatch --parsable \
  --account="$ALLIANCE_ACCOUNT" \
  --dependency="afterok:${TARGET_JOB_ID}" \
  scripts/slurm/analyze.sbatch)
echo "Submitted analysis: $ANALYZE_JOB_ID"
