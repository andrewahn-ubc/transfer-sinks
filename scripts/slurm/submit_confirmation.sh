#!/usr/bin/env bash
set -euo pipefail

: "${ALLIANCE_ACCOUNT:?Set ALLIANCE_ACCOUNT to your real account, for example def-yourpi}"

SOURCE_JOB_ID=$(sbatch --parsable \
  --account="$ALLIANCE_ACCOUNT" \
  --array=1-2 \
  scripts/slurm/source.sbatch)
echo "Submitted confirmation sources: $SOURCE_JOB_ID"

TARGET_JOB_ID=$(sbatch --parsable \
  --account="$ALLIANCE_ACCOUNT" \
  --array=3-8 \
  --dependency="afterok:${SOURCE_JOB_ID}" \
  scripts/slurm/targets.sbatch)
echo "Submitted confirmation targets: $TARGET_JOB_ID"

ANALYZE_JOB_ID=$(sbatch --parsable \
  --account="$ALLIANCE_ACCOUNT" \
  --dependency="afterok:${TARGET_JOB_ID}" \
  scripts/slurm/analyze.sbatch)
echo "Submitted confirmation analysis: $ANALYZE_JOB_ID"
