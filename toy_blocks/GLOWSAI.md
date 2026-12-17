# Toy Blocks on GlowsAI: runbook

Task `HCIS-ToyBlocksCollection-SingleArm-v0`, evaluated with the unchanged
`eval/toy_blocks_collection_eval.py`. The full reasoning (success predicate,
collection/eval position gap, coverage spec) is in `TOY_BLOCKS.md` outside the
repository; this file has only the commands, with paths that work on GlowsAI.

Deadline: report/slides **21 Dec 2026, 12:00**; presentation 22 Dec, 09:00.
**Release the GPU instance whenever you stop.** Back up first (step 7).

## Two terminals

| Terminal | Where | Used for |
|---|---|---|
| **HOST** | VNC desktop terminal, as `glows`, repo root | `make install-gen`, data checks, training, backups |
| **SIM** | `make launch-isaaclab-glowsai-4090` (or `-l40s`) from a HOST terminal | recording (`generate.py`) and rollout |

The container sees the repository at `/workspace/physicalai`; `datasets/`,
`outputs/` and `toy_blocks/logs/` are the same folders as on the host.
The container is deleted on exit: keep everything inside the repository.
In every new terminal: `source toy_blocks/env.sh` (run it on the HOST first, so
`toy_blocks/logs/` belongs to `glows`).

## 1. Instance

Log in at <https://platform.glows.ai/team/login>. **Create New** -> Pay-as-you-go,
GPU, **NVIDIA GeForce RTX 4090** (or L40S; not A100/H100: no RT cores) ->
Official images, type *Virtual Machine* -> **Isaac Sim 5.1.0 Isaac Lab 2.3.2**
(Ubuntu 24.04, driver 580, Docker + NVIDIA Container Toolkit) -> Complete Checkout.
In **My Instances**, wait for *Running*; the *Access* tab gives the SSH command,
password, and the *VNC Port 5901* address. SSH in, run
`/opt/TurboVNC/bin/vncpasswd`, connect with TightVNC Viewer to the VNC address.
In the VNC terminal:

```bash
su - glows
conda deactivate        # repeat until no (env) prefix is shown
git clone --recurse-submodules -b toy-blocks-glowsai \
  https://github.com/Limardi/physical-ai26-course-project.git
cd physical-ai26-course-project
git remote add upstream https://github.com/HCIS-Lab/physical-ai26-course-project.git
bash toy_blocks/glowsai_check.sh
```

Fix every `[FAIL]` before continuing; `[warn]` lines give the fix command.

## 2. Install (HOST)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"   # if uv missing
sudo apt-get update && sudo apt-get install -y ffmpeg                                     # if ffmpeg missing
make install-gen
hf auth login --token <YOUR_HF_TOKEN>     # optional: needed only to push backups to the Hub
export HF_USER=<your-hf-username>         # or leave unset: datasets go under datasets/local/
source .venv/bin/activate
source toy_blocks/env.sh
python toy_blocks/generate_positions.py --print-plan    # offline check, no simulator
```

Then open a second VNC terminal (`su - glows`, `cd` to the repo, `conda deactivate`):

```bash
make launch-isaaclab-glowsai-4090     # first run builds the image: allow 20-40 min
```

**This launch accepts the NVIDIA Isaac Sim EULA and privacy terms**
(`OMNI_KIT_ACCEPT_EULA=Y`, `PRIVACY_CONSENT=Y`). The first Isaac Sim start
compiles shaders for several minutes. Inside the container:

```bash
export HF_USER=<same value as on the host>
source toy_blocks/env.sh
```

## 3. Smoke test, then baseline recording (SIM)

```bash
python scripts/datagen/generate.py \
  --task "$TASK" --num_envs 1 --num_demos 1 --seed 7 \
  --device cuda --enable_cameras --headless \
  --record --use_lerobot_recorder \
  --lerobot_dataset_repo_id "$HF_USER/toy-blocks-smoke" \
  2>&1 | tee "$LOGS/smoke.txt"
```

Check that an episode was saved (`datasets/$HF_USER/toy-blocks-smoke/meta/info.json`
has `total_episodes: 1`, state `(9,)`, action `(8,)`, both cameras). Exit code 0
alone proves nothing. Watch it once without `--headless` on the VNC desktop to
see all three blocks go into the box. Then:

```bash
python scripts/datagen/generate.py \
  --task "$TASK" --num_envs 1 --num_demos 50 --seed 7 \
  --device cuda --enable_cameras --headless \
  --record --use_lerobot_recorder \
  --lerobot_dataset_repo_id "$HF_USER/$BASE_DATA" \
  2>&1 | tee "$LOGS/baseline-recording.txt"
```

50 is an attempt budget; note attempts and saved episodes separately. If
recording is slow, try `--num_envs 2` or `4` for **both** datasets.

## 4. Check the data, then train (HOST)

If the HOST reports `Permission denied` on `datasets/` or `outputs/`:
`make fix-perms CONTAINER_NAME=isaaclab-glowsai-4090` (or `-l40s`).

```bash
lerobot-dataset-viz --repo-id "$HF_USER/$BASE_DATA" \
  --root "datasets/$HF_USER/$BASE_DATA" --episode-index 0
uv run python scripts/store.py ingest --dataset "datasets/$HF_USER/$BASE_DATA" \
  --task "$TASK" --name "$BASE_DATA"
uv run python scripts/store.py verify --store "stores/$BASE_DATA" --spec "$SPEC" \
  --json "$LOGS/baseline-coverage.json"
train_one "$BASE_DATA" toy-blocks-act-baseline-v1 2>&1 | tee "$LOGS/baseline-training.txt"
```

`train_one` (from `env.sh`) runs ACT: batch `$TRAIN_BATCH` (default 8), `$TRAIN_STEPS`
(default 10,000) steps, seed 7, ImageNet backbone, W&B off. Use identical values
for both runs. If it runs out of memory, `export TRAIN_BATCH=4` and keep it for both.

## 5. Evaluate the baseline (SIM)

```bash
python scripts/rollout.py --task eval/toy_blocks_collection_eval.py \
  --policy_type lerobot-act \
  --policy_checkpoint_path outputs/train/toy-blocks-act-baseline-v1/checkpoints/last/pretrained_model \
  --device cuda --enable_cameras --num_envs 1 \
  --eval_rounds 50 --seed 42 \
  2>&1 | tee "$LOGS/baseline-evaluation.txt"
```

Do not add `--headless`: `rollout.py` always opens an app window for its keyboard
controller (line 272) and fails with `'NoneType' object has no attribute
'get_keyboard'` without a display. Run it from a terminal on the VNC desktop, or
`export DISPLAY=:1` first.

**With a video of every episode (preferred).** `toy_blocks/rollout_video.py` runs the
same `rollout.py` (same scoring, seed and log) and writes
`outputs/rollout_videos/<timestamp>/ep<NNN>_<status>.mp4` (front | wrist cameras,
30 fps; NNN = the log's 0-based `episode`). It also works with `--headless`:

```bash
python toy_blocks/rollout_video.py -- --task eval/toy_blocks_collection_eval.py \
  --policy_type lerobot-act \
  --policy_checkpoint_path outputs/train/toy-blocks-act-baseline-v1/checkpoints/last/pretrained_model \
  --device cuda --enable_cameras --headless --num_envs 1 \
  --eval_rounds 50 --seed 42 \
  2>&1 | tee "$LOGS/baseline-evaluation.txt"
```

Copy the checkpoint first if you want an untouched copy; rollout may rewrite its
config. Note the printed `outputs/rollout/<timestamp>.jsonl`. On the HOST:

```bash
export BASE_ROLLOUT=outputs/rollout/<timestamp>.jsonl
uv run python scripts/store.py compare --store "stores/$BASE_DATA" --spec "$SPEC" \
  --rollout-log "$BASE_ROLLOUT" --json "$LOGS/baseline-comparison.json"
```

## 6. Improved data at the evaluation positions, retrain, re-evaluate

SIM:

```bash
python toy_blocks/generate_positions.py \
  --config toy_blocks/collection_eval_positions_v1.json --execute-sim -- \
  --task "$TASK" --num_envs 1 --num_demos 50 --seed 7 \
  --device cuda --enable_cameras --headless \
  --record --use_lerobot_recorder --lerobot_dataset_repo_id "$HF_USER/$IMP_DATA" \
  2>&1 | tee "$LOGS/improved-recording.txt"
```

This adapter is untested in the simulator. Run it with `--num_demos 1` and a
throwaway repo ID first, and check that the blocks start near the evaluation
positions (green 3.45/0.82, blue 3.33/0.82, red 3.39/0.72).

HOST:

```bash
uv run python scripts/store.py ingest --dataset "datasets/$HF_USER/$IMP_DATA" \
  --task "$TASK" --name "$IMP_DATA"
uv run python scripts/store.py verify --store "stores/$IMP_DATA" --spec "$SPEC" \
  --json "$LOGS/improved-coverage.json"
train_one "$IMP_DATA" toy-blocks-act-position-v2 2>&1 | tee "$LOGS/improved-training.txt"
```

SIM: the rollout from step 5 with
`outputs/train/toy-blocks-act-position-v2/...` and `$LOGS/improved-evaluation.txt`.
HOST: `compare` with `stores/$IMP_DATA`, `IMP_ROLLOUT` and
`$LOGS/improved-comparison.json`. Fill in `toy_blocks/results_template.json`.

## 7. Back up before every release

Releasing the instance may delete its disk. From your PC (PowerShell),
with the SSH host/port from GlowsAI:

```powershell
scp -P <port> -r <ssh-user>@<host>:/home/glows/physical-ai26-course-project/toy_blocks/logs D:\uni\Homework\physicalAI\final-project\results\
scp -P <port> -r <ssh-user>@<host>:/home/glows/physical-ai26-course-project/outputs/rollout D:\uni\Homework\physicalAI\final-project\results\
```

Datasets and checkpoints are large; push them to the Hub instead (after `hf auth login`):

```bash
hf upload "$HF_USER/$BASE_DATA" "datasets/$HF_USER/$BASE_DATA" --repo-type dataset --private
hf upload "$HF_USER/toy-blocks-act-baseline-v1" \
  outputs/train/toy-blocks-act-baseline-v1/checkpoints/last/pretrained_model --private
```
