# Transfer-Sink / Critic-Reset MVP

This repository is a pinned fork of the official Reset-Distill implementation for
*The Prevalence of Negative Transfer in Continual Reinforcement Learning*. The
experiment layer tests one question on the reported
`sweep-into-v2 → push-wall-v2` transition: does retaining the source actor while
resetting only the critic restore target learning relative to carrying the whole
actor–critic agent?

This is a go/no-go mechanism pilot. One transition and three seeds cannot establish
a general transfer-sink phenomenon or publication-level evidence.

## What is implemented

- Official Garage SAC losses and updates through `garage.torch.algos.sac.SAC`.
- Runtime assertions for MT50 index 46 (`sweep-into-v2`) and index 39
  (`push-wall-v2`).
- Exactly three target conditions: `scratch`, `carry_all`, and
  `carry_actor_reset_critic`.
- One source checkpoint per seed, reused by all target conditions.
- Fresh replay, actor/Q/entropy optimizers, entropy temperature, counters, and
  target environment state for every target condition.
- Matched fresh critics for `scratch` and `carry_actor_reset_critic`.
- Deterministic evaluation at step 0 and every configured interval; success is the
  maximum `info["success"]` over each episode.
- Resumable latest checkpoints, network-only final checkpoints, local CSV/JSONL
  logs, version capture, plots, tables, and automatic gate reports.
- An Apptainer definition and staged Narval Slurm jobs. W&B and rendering are off.

The optional `reset_actor_carry_critic` condition is intentionally not implemented
in this MVP.

## Repository provenance

The branch starts from Reset-Distill commit
`0fa3158f6f0f41631a57e27b6c3243cffe74f957` (upstream `main`, fetched 2026-08-25).
See [IMPLEMENTATION_NOTES.md](IMPLEMENTATION_NOTES.md) for the exact changes and
upstream defects found during the audit.

## Publish and clone on Narval

From this local folder, create an empty remote repository and then run:

```bash
git status
git add .
git commit -m "Implement transfer-sink critic-reset MVP"
git remote add origin git@github.com:YOUR_USER/Transfer-Sink.git
git push -u origin codex/transfer-sink-mvp
```

On Narval:

```bash
cd "$HOME"
git clone --branch codex/transfer-sink-mvp \
  git@github.com:YOUR_USER/Transfer-Sink.git
cd Transfer-Sink
export TRANSFER_SINK_REPO="$PWD"
```

Use your institution's preferred HTTPS URL instead if SSH credentials are not
configured on Narval.

## Build the pinned environment on Narval

The image is built under `$SCRATCH`, not `$HOME`:

```bash
cd "$TRANSFER_SINK_REPO"
bash scripts/build_container.sh
```

The build script creates `$SCRATCH/containers/transfer-sink-v2.sif`, runs
`pytest -q` inside that image, and performs a CPU environment validation. Building
requires internet access; completed training jobs do not.

Then request a scheduled/interative A100 MIG allocation and validate GPU access:

```bash
module load apptainer
apptainer exec --nv \
  -B "${SCRATCH}:${SCRATCH}" \
  "${SCRATCH}/containers/transfer-sink-v2.sif" \
  python -m transfer_sink.cli validate-env \
    --config configs/transfer_sink_mvp.yaml \
    --require-cuda
```

Do not submit a scientific run until this command and the smoke run pass in the
same image.

## Smoke run

The local script executes one 20k-step source plus all three 20k-step target
conditions:

```bash
apptainer exec --nv \
  -B "${SCRATCH}:${SCRATCH}" \
  "${SCRATCH}/containers/transfer-sink-v2.sif" \
  env TRANSFER_SINK_REQUIRE_CUDA=1 bash scripts/run_local_smoke.sh
```

You can preserve its output at a known location with:

```bash
export TRANSFER_SINK_SMOKE_ROOT="${SCRATCH}/transfer_sink_smoke"
```

Smoke metrics have no scientific meaning.

## Measure runtime before requesting 24 hours

Submit the 100k-step source benchmark with your real Alliance account:

```bash
export ALLIANCE_ACCOUNT="def-YOUR_PI"
sbatch --account="$ALLIANCE_ACCOUNT" scripts/slurm/benchmark.sbatch
```

Read:

```text
$SCRATCH/transfer_sink_benchmark/source/seed_0/runtime_summary.json
```

It reports steps/second, steps/hour, estimated hours for 3M steps, and peak GPU
memory. Adjust `#SBATCH --time` before the full run. If the measured peak does not
fit `a100_1g.5gb`, change the request to `a100_2g.10gb`; do not request a full A100
without a measured reason.

## Run the seed-0 scientific screen

```bash
cd "$TRANSFER_SINK_REPO"
export ALLIANCE_ACCOUNT="def-YOUR_PI"
bash scripts/slurm/submit_mvp.sh
```

This submits one source job, three dependent target jobs, and a dependent CPU
analysis job. Inspect:

```text
$SCRATCH/transfer_sink_mvp/analysis/decision_report.md
```

Only launch confirmation when the report says the four seed-0 runs are complete
and the launch gate supports follow-up:

```bash
bash scripts/slurm/submit_confirmation.sh
```

This adds source seeds 1–2, their six target jobs, and a final analysis job. Slurm
submission scripts require `ALLIANCE_ACCOUNT`; no account name is guessed or
hard-coded.

## Direct CLI

```bash
python -m transfer_sink.cli train-source \
  --config configs/transfer_sink_mvp.yaml \
  --seed 0 \
  --output-root "$SCRATCH/transfer_sink_mvp" \
  --resume auto

python -m transfer_sink.cli train-target \
  --config configs/transfer_sink_mvp.yaml \
  --seed 0 \
  --condition carry_actor_reset_critic \
  --source-checkpoint \
    "$SCRATCH/transfer_sink_mvp/source/seed_0/checkpoints/final.pt" \
  --output-root "$SCRATCH/transfer_sink_mvp" \
  --resume auto

python -m transfer_sink.analyze \
  --run-root "$SCRATCH/transfer_sink_mvp" \
  --output-dir "$SCRATCH/transfer_sink_mvp/analysis"
```

`--resume auto` loads only the same run's `latest.pt`. Source optimizer/replay/
entropy state is never loaded when a target condition is initialized.

## Outputs

Each run contains its effective `config.json`, `versions.json`, `metrics.csv`,
`events.jsonl`, `runtime_summary.json`, and `checkpoints/{latest,final}.pt`.
Target runs also contain `initialization_audit.json` with parameter hashes and
fresh-state checks. Analysis creates the three required plots, Markdown/CSV tables,
per-seed metrics, and `decision_report.md`.

The `latest.pt` checkpoint includes replay and optimizer state and can be large.
`final.pt` is network-only and is the source artifact used by target conditions.
