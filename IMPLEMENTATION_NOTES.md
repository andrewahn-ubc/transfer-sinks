# Implementation notes

## Narval container dependency exception

`deepmind-lab==1.0` was removed from the Narval-specific pip manifest because
DeepMind Lab does not publish that package/version on PyPI, causing every
Apptainer build to fail during `mamba env create`. The transfer-sink MVP uses
MetaWorld only, so Garage now treats DeepMind Lab as an optional import and
raises an explicit error only when `env_type="dmlab"` is requested. The
upstream `environment.yaml` remains unchanged.

## Provenance

- Official repository: `https://github.com/hongjoon0805/Reset-Distill.git`
- Imported upstream commit: `0fa3158f6f0f41631a57e27b6c3243cffe74f957`
- Upstream commit date: 2025-05-21
- Experiment layer implemented: 2026-08-25
- MetaWorld baseline: v2 API, package `metaworld==0.1.0`

The vendored `garage/` tree and SAC implementation remain the base. The new runner
calls the official `SAC.train_once()`, which owns critic objectives, actor objective,
automatic entropy tuning, optimizer steps, and target-network updates. SAC was not
rewritten.

## Audited upstream behavior and explicit fixes

### Target-Q2 filename regression

Upstream `garage/torch/algos/sac.py` assigned the ordinary MetaWorld target-Q2
filename from the target-Q1 template:

```text
target_qf2_model_name = target_qf1_metaworld_...
```

That line is corrected to `target_qf2_metaworld_...`. The experiment layer does not
use this filename-based loader: it stores one structured checkpoint with explicit
`actor`, `q1`, `q2`, `target_q1`, and `target_q2` keys. The regression is covered by
`tests/test_condition_initialization.py` using intentionally different target-Q1
and target-Q2 values.

### Hidden carried state

Upstream two-task loading occurs inside an already constructed SAC object and its
task-change method resets replay and alpha but does not recreate all optimizers.
For causal isolation, each target CLI process now constructs a new SAC instance.
Only required network state dictionaries are then loaded. Tests assert empty replay,
empty actor/Q/entropy optimizer states, step zero, and identical initial entropy.

### Matched initialization

The actor and critic modules are initialized under separate deterministic seeds.
Both `scratch` and `carry_actor_reset_critic` use `20_000 + experiment_seed` for the
ordered Q1/Q2 construction, and their target critics are copied from the matching
online critics. Parameter equality is tested and hashes are recorded per target run.

### Task goal behavior

Upstream `CLTaskSampler` selects the first task object for each named MetaWorld task
(`self._task_map[env_name][0]`). The experiment layer preserves that fixed-goal
behavior and records `goal_index: 0`, benchmark seed, environment seed, and available
goal count. All target conditions for a seed receive the same task object derivation,
warm-up RNG, and evaluation episode seeds.

### Environment dependencies

The official `environment.yaml` omits packages imported by the vendored Garage tree
(`akro` and `dowel`) and does not include the required test/plot tools. The original
file remains unchanged. The Narval copy removes its machine-specific `prefix`, adds
`akro==0.0.8`, `dowel==0.0.4`, `pytest==7.4.4`, `matplotlib==3.5.3`, and
`tabulate==0.9.0`, and preserves the required scientific pins.

After a cold build exceeded a three-hour allocation, the Narval copy was audited for
redundant CUDA packages. The pinned Conda PyTorch binary depends on the
`pytorch-cuda=11.6` metapackage, which in turn installs the complete CUDA compiler,
profiler, developer-header, and sample stack. The container now installs the
official `torch==1.13.1+cu116` wheel instead. That wheel and Apptainer's `--nv`
driver injection provide the CUDA 11.6 runtime without the development toolkit. No
experiment code compiles CUDA. Unused torchaudio, torchvision, FFmpeg, Ultralytics,
and OpenCV packages were also removed; the scientific versions of Python, PyTorch,
Gym, MetaWorld, MuJoCo, and NumPy are unchanged. `ray==2.2.0` was added because the
vendored Garage sampler package imports its Ray sampler eagerly.

The container still installs the MuJoCo 2.1 binary expected by
`mujoco-py==2.1.2.14`, exports its explicit discovery path, and uses OSMesa for
headless operation.

Container creation is submitted as a 12-hour, eight-CPU, 32-GB CPU-only Slurm job.
It builds and validates a temporary image, then atomically publishes the final SIF;
a timeout or failed validation cannot overwrite an existing valid image.

## Training semantics

- Budgets count total environment interactions, including uniform random warm-up.
- One SAC update is performed after each environment step once replay reaches the
  configured warm-up size. Evaluation transitions are never inserted into replay.
- Replay sampling uses a dedicated checkpointable NumPy RNG. Warm-up uses a separate
  RNG. Deterministic evaluation calls the policy distribution mean directly so it
  does not consume training-policy Torch randomness.
- Time-limit truncations are stored as non-terminal, matching upstream SAC behavior.
- Evaluation rebuilds a seeded environment and uses fixed episode seeds across
  conditions. Episode return is undiscounted; episode success is max-over-steps.

## Checkpoint/resume

`latest.pt` contains networks, target networks, optimizers, entropy state, replay,
RNG state, counters, and recent losses. `final.pt` deliberately contains network
weights and provenance but no replay or optimizer state, so it is safe to use for
target initialization.

Checkpoints are scheduled at multiples of 100,000 steps (10,000 in smoke mode),
which are divisible by the 500-step time limit. If an environment terminates early
at exactly the interruption boundary, resume starts a fresh episode; exact rollout
identity is therefore guaranteed only where the environment's deterministic episode
boundary permits it. Final counters and output completeness are always restored and
tested.

## Scientific scope

The implementation intentionally excludes actor-reset/critic-carry, MetaWorld v3,
new architectures, new continual-learning losses, videos, distributed RL,
hyperparameter sweeps, and statistical significance tests. Analysis displays every
seed and reports mean/std and paired effects without p-values.
