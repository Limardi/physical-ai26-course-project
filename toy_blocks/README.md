# Toy Blocks Collection: team handoff

Read this first. It records what the team has done, where every result is,
and what is left. Commands are in `GLOWSAI.md` (setup) and below (next steps).

## The project

- Course: Physical AI (TAICA), final project, **Entry Level**, task
  **Toy Blocks Collection**. Team of 6.
- Task id `HCIS-ToyBlocksCollection-SingleArm-v0`. A Franka arm must put 3 blocks
  (green, blue, red) into `storage_box` within 60 s. Official evaluation:
  `eval/toy_blocks_collection_eval.py` (do not edit it), 50 trials, seed 42.
- Pipeline: scripted teacher records demos (`scripts/datagen/generate.py`, saves
  successful episodes only) -> coverage check (`scripts/store.py`) -> train ACT
  (`lerobot-train`, via `train_one` in `env.sh`) -> evaluate (`scripts/rollout.py`,
  here wrapped by `toy_blocks/rollout_video.py` to save one MP4 per trial).
- Policy: ACT (Action Chunking with Transformers), 52M parameters, ResNet18
  backbone, chunk size 50. Camera images + joint state in, joint actions out.
  No language input; it is not a VLA.
### NTHU rules (NTU COOL announcements, 4/11/14 Dec 2026; these override the spec PDF)

- **Entry Level only.** The Advanced Level and the leaderboard are not evaluated for NTHU.
- **Submit by 21 Dec 2026, 12:00 (noon)** on NTU COOL, NTHU satellite course,
  assignment *Course Project: Robot Learning from Evaluation Feedback* (file upload):
  the report PDF **and the presentation slides (PPT)**.
- **In-person presentation 22 Dec 2026, 09:00-12:00, Room 128, C.L. Liu Building
  (Old EECS Building). Attendance is mandatory for every member.**
- NTHU grading: technical report 40% (single English PDF, follows the spec);
  group presentation 30% (**5 minutes**, English; **2 members are picked at random
  on the spot**, so everyone must be able to present it; cover task description,
  method, key learnings); individual Q&A 30% (10 minutes per group, **one question
  per student**, so everyone must understand the whole pipeline). 15 minutes per group.
- Repository hotfix (14 Dec: joint damping 10 everywhere, per-episode seeding):
  this branch already includes it (upstream `60e3e6e`), so all our data and
  evaluations use the fixed code.

### What is graded (spec PDF)

Data quality; policy performance (success rate); rigour and reproducibility;
coverage and generalisation analysis; failure analysis with evidence-based
improvement; report; presentation. The report must contain:

- data visualisation made with the provided tool (`lerobot-dataset-viz`);
- the coverage spec and why it was chosen; coverage figures;
- success inside vs outside the covered area (`store.py compare`);
- training loss curves;
- success rate over N trials, with the success criterion stated;
- rollout screenshots; discussion;
- work distribution in %, summing to 100;
- **public** links to the Hugging Face datasets, the best checkpoint, and GitHub.

Spec report limit: at most 15 pages including references and appendices.

## Key finding so far

The scripted teacher's default block layout
(`packages/simulator/src/simulator/tasks/toy_blocks_collection/toy_blocks_collection_env_cfg.py`)
does not match the evaluation layout:

| Block | Collection default (±5 cm) | Evaluation (±3 cm) |
|---|---|---|
| green | (3.25, 0.95) | (3.45, 0.82) |
| blue | (3.40, 0.80) | (3.33, 0.82) |
| red | (3.50, 0.90) | (3.39, 0.72) |

Even the colour order differs (green and red move over 20 cm). A policy trained
on the default layout has never seen the evaluation positions, which is why the
baseline scores 0%. Round 2 recorded data in the evaluation layout instead
(`toy_blocks/collection_eval_positions_v1.json` + `toy_blocks/generate_positions.py`).

Coverage spec: `toy_blocks/object_pose_eval_v1.ttl`. Per block, the evaluation
area is split into 3 cm cells (4 cells per block, 12 in total), each needing at
least 2 episodes.

## Results so far

| Step | Result |
|---|---|
| Baseline data (default layout), 100 attempts | **65 episodes** saved, 2,425 frames each. Coverage **NOT met, 0/12 cells** |
| Baseline ACT, 10k steps, batch 8 | Loss 7.15 -> 0.108. 13.5 min on L40S. Quick tests 0/5 and 0/3 |
| Baseline ACT, 50k steps, batch 8 | 1 h 09 min on L40S. **Official evaluation: 0/50 (0%)** |
| Round 2 data (evaluation layout), 64 attempts, 4 envs, seed 7 | **47 episodes** saved (73%). Coverage **met, 12/12 cells** |
| v2 ACT, 50k steps, batch 8 (47 demos) | Loss 0.037. **Official evaluation: 12/50 (24%)** |
| v3 data (±5 cm, full evaluation lighting) | 49 new episodes; v2+v3 dataset = **96 episodes**. Coverage met: positions 12/12 (both specs), lighting 9/9 |
| v2 with re-planning every 10 steps | 0/28, stopped early (robot barely moves) |
| v2+v3 ACT, 50k steps, batch 8 (96 demos) | **Official evaluation: 13/50 (26%)** |
| All 3 datasets + image augmentation, 100k steps (161 demos) | **Official evaluation: 17/50 (34%)** (run 4 below) |
| Same, chunk size 100 (`TRAIN_CHUNK=100`) | **Official evaluation: 46/50 (92%), best** |
| Same as run 4 + temporal ensembling / 50k checkpoint / + 63 recovery demos | 3/50, 0/50, 10/50 (see `toy_blocks/RESULTS.md`) |

All official evaluations: 50 trials, seed 42, on the RTX 5090 server. See
"Results 19 Dec" below for the analysis.

Training used W&B off (`TRAIN_WANDB=false`; W&B init timed out on the VM), so
loss values come from the training logs, not W&B.

## Where everything is (Hugging Face, account `VLimardi`)

| Repo | Type | Contents |
|---|---|---|
| `VLimardi/toy-blocks-baseline-v1` | dataset | Baseline data, 65 episodes |
| `VLimardi/toy-blocks-position-v2` | dataset | Round 2 data, 47 episodes |
| `VLimardi/toy-blocks-act-baseline-v1` | model | Baseline ACT 50k (`pretrained_model` only) |
| `VLimardi/toy-blocks-act-baseline-10k` | model | Baseline ACT 10k |
| `VLimardi/toy-blocks-results` | dataset | `logs/` (recording, training, evaluation logs), `stores/` (coverage results + figures), `rollout_logs/` (per-trial `.jsonl`), `rollout_videos/` (one MP4 per trial) |

Code: GitHub `Limardi/physical-ai26-course-project`, branch `toy-blocks-glowsai`.

Useful files inside `toy-blocks-results`:

- `logs/baseline-training-50k.txt`: training loss for the 50k run.
- `logs/baseline-evaluation.txt`: the 0/50 evaluation.
- `logs/improved-recording.txt`: round 2 recording (47 success, 17 fail).
- `stores/toy-blocks-baseline-v1/figures/`, `stores/toy-blocks-position-v2/figures/`:
  coverage figures, one per block.
- `rollout_videos/<timestamp>/epNNN_<status>.mp4`: front and wrist camera side by
  side; the newest timestamp folder is the 50-trial baseline evaluation.

Download, e.g.: `hf download VLimardi/toy-blocks-results --repo-type dataset --local-dir results`.

## What is left

### A. GPU work (one person, new GlowsAI instance)

Everything from the first instance is uploaded, so it can be released. Credits: about 18 left at
0.83/h on L40S. Setup takes about 1 hour (`GLOWSAI.md`, steps 1-2).

1. Get the round 2 data:
   `hf download VLimardi/toy-blocks-position-v2 --repo-type dataset --local-dir datasets/VLimardi/toy-blocks-position-v2`
2. Train v2 with the **same settings** as the baseline (HOST, inside tmux):
   ```bash
   export HF_USER=VLimardi; source toy_blocks/env.sh
   TRAIN_WANDB=false TRAIN_STEPS=50000 train_one "$IMP_DATA" toy-blocks-act-position-v2 \
     2>&1 | tee "$LOGS/improved-training.txt"      # about 70 min on L40S
   ```
3. Official evaluation with videos (about 1.5-2 h):
   ```bash
   docker exec -it isaaclab-glowsai-l40s bash toy_blocks/run_eval.sh \
     outputs/train/toy-blocks-act-position-v2/checkpoints/last/pretrained_model improved-evaluation
   ```
4. Coverage comparison for both models (HOST):
   ```bash
   uv run python scripts/store.py ingest --dataset datasets/VLimardi/toy-blocks-position-v2 --task $TASK --name toy-blocks-position-v2
   uv run python scripts/store.py compare --store stores/toy-blocks-position-v2 --spec $SPEC \
     --rollout-log outputs/rollout/<v2 eval>.jsonl --json $LOGS/improved-comparison.json
   ```
   Do the same for the baseline (`stores/toy-blocks-baseline-v1` + the baseline
   evaluation `.jsonl` from `rollout_logs/`).
5. Upload the v2 model and new logs/videos to Hugging Face, make them public,
   then **Release** the instance (Release deletes the disk: upload first).

### B. Work without a GPU (can start now, in parallel)

- Loss curves: parse `logs/baseline-training-50k.txt` (and later
  `improved-training.txt`) and plot loss vs step.
- Coverage figures: copy from `stores/*/figures/`; explain the spec rationale.
- Failure analysis: watch `rollout_videos/` and classify why each trial failed
  (e.g. never reaches a block, wrong block, drops it, misses the box, times out).
  Take rollout screenshots from the videos.
- Data visualisation: `lerobot-dataset-viz` on one episode of each dataset.
- Report and slides: method, the layout-mismatch finding, results table,
  before/after comparison, discussion, work distribution (%), public links.

### C. Getting started as a teammate

- Code: `git clone -b toy-blocks-glowsai https://github.com/Limardi/physical-ai26-course-project.git`
- Results (no GPU needed): `pip install -U huggingface_hub`, then
  `hf download VLimardi/toy-blocks-results --repo-type dataset --local-dir results`.
- GPU work: ask the team leader for the GlowsAI login, then follow `GLOWSAI.md`
  and section A. Never paste passwords or tokens into chat, code or the report.

## Pitfalls already hit (save time)

- `scripts/rollout.py` crashes with `'NoneType' object has no attribute
  'get_keyboard'` when there is no display. Use `toy_blocks/rollout_video.py
  ... --headless` (or `run_eval.sh`), which stubs the keyboard and saves videos.
- W&B init timed out on the VM: train with `TRAIN_WANDB=false`; delete the empty
  output folder before retrying (`train_one` refuses an existing job name).
- Files written inside the container belong to root: `make fix-perms
  CONTAINER_NAME=isaaclab-glowsai-l40s`, or
  `docker exec isaaclab-glowsai-l40s chown -R 1000:1000 /workspace/physicalai/<dir>`.
- `generate.py` saves only successful episodes: "N attempts" gives fewer episodes.
- Run long jobs in `tmux`; Ctrl+C in a terminal kills the run (copy with Ctrl+Shift+C).
- Idle instances still bill. There is no Stop button; Release deletes the disk.
- `toy_blocks/run_record_positions.sh` hardcodes `HF_USER=VLimardi` by default.

## Rules

- Never commit tokens, datasets or checkpoints to GitHub (course rule 7.2).
  Datasets and models go to Hugging Face.
- Do not edit `eval/toy_blocks_collection_eval.py`.
- Keep training settings identical between the baseline and v2 so the
  comparison is fair; note any change in the report.

## Agreed plan (19 Dec): v2, v2+v3, re-planning

All commands from the repository root. `docker exec -it isaaclab-glowsai-l40s bash` for the container ones.

1. Host: `hf download VLimardi/toy-blocks-position-v2 --repo-type dataset --local-dir datasets/VLimardi/toy-blocks-position-v2`
2. Container, at the same time on one GPU:
   - train v2: `export HF_USER=VLimardi; source toy_blocks/env.sh; TRAIN_WANDB=false TRAIN_STEPS=50000 train_one "$IMP_DATA" toy-blocks-act-position-v2 2>&1 | tee "$LOGS/v2-training.txt"`
   - record v3: `bash toy_blocks/run_record_v3.sh 64` (copies v2 to `toy-blocks-position-v2v3`, then appends episodes with ±5 cm positions and the evaluation's lighting 2500–8000, 3000–6500 K; profile `collection_eval_positions_v3.json`)
3. Evaluate v2: `bash toy_blocks/run_eval.sh outputs/train/toy-blocks-act-position-v2/checkpoints/last/pretrained_model v2-evaluation`
4. Train v2+v3: `TRAIN_WANDB=false TRAIN_STEPS=50000 train_one "$V2V3_DATA" toy-blocks-act-position-v2v3 2>&1 | tee "$LOGS/v2v3-training.txt"`
5. Evaluate v2+v3 the same way (`v2v3-evaluation`), then the better model with re-planning every 10 steps: `bash toy_blocks/run_eval.sh <ckpt> <best>-h10-evaluation 10`
6. Coverage: `store.py ingest` the v2v3 dataset and `verify` it against both `object_pose_eval_v1.ttl` (eval area) and `object_pose_eval_v3.ttl` (wider ±5 cm area).
7. Upload datasets, models, logs and videos to Hugging Face, then release the instance.

## Results 19 Dec (v2, v2+v3)

Machines: training on the lab RTX PRO 6000 (`pro6000`; Isaac Sim crashes on its
595 driver, so training only), recording and evaluation on the RTX 5090 server
(`vmlab831`, tmux session `tb`). GPU users: Vincent and Jo.
Run all evaluations on the same machine: identical trials gave 6/20 on a local
RTX 5070 and 2/20 on the 5090.

| Model | Demos | Frames | Passes over the data (50k × batch 8) | Official result |
|---|---|---|---|---|
| Baseline | 65 (default layout) | 157,625 | ~2.5 | 0/50 |
| v2 | 47 | 113,975 | ~3.5 | 12/50 (24%) |
| v2+v3 | 96 | 232,800 | ~1.7 | 13/50 (26%) |

Findings (from the rollout videos; `toy_blocks/blocks_in_box.py` counts blocks
in the box on each video's last front frame):

- **All or nothing.** v2: 36 trials ended with 0 blocks in the box, 2 with 2,
  12 with 3. If the first block (green bridge) is picked, the rest usually follow.
- **The first grasp is the bottleneck.** Typical failure: the gripper lands a
  few cm off, nudges or rotates the bridge, then hovers until the 60 s timeout.
  No demo shows a rotated bridge or a retry.
- **More data and full lighting barely helped overall.** Same 50 trials: v2+v3
  13/50 vs v2 12/50. Both solved 7; v2+v3 alone solved 6, v2 alone 5. (After 29
  trials it looked like 9 vs 5; the last 21 trials evened it out.)
- **Lighting: small shift, not a fix.** Dark light: v2 1/14 -> v2+v3 3/14; cool
  light: 2/13 -> 4/13; medium brightness (v2's training range): 8/22 -> 7/22.
  The per-cell numbers are small, so treat these as trends.
- **Re-planning every 10 steps** (`run_eval.sh <ckpt> <name> 10`) made it worse.

### Run 4: all 3 datasets + image augmentation, 100k steps: 17/50 (34%)

- Data: baseline + v2 + v3 merged into `toy-blocks-all3` (161 episodes,
  390,425 frames). The baseline's other layout adds grasp variety.
- Image augmentation during training (on the fly): brightness, contrast,
  saturation, hue, sharpness. No affine shift/rotation: the cameras are fixed
  and a shifted image would teach wrong block positions.
- 100k steps (~2 passes over the data); started 16:58 on the 5090, evaluation
  followed automatically. Training loss 0.033. Evaluation log
  `outputs/rollout/20261219-193034.jsonl`: 17/50, 8 trials solved that no
  earlier model solved.
- Caveat: data, augmentation and steps change together, so a gain cannot be
  pinned on one of them.

Commands (repository root, on the 5090):

```bash
HF_LEROBOT_HOME=$PWD/datasets lerobot-edit-dataset --repo_id VLimardi/toy-blocks-all3 \
  --operation.type merge \
  --operation.repo_ids '["VLimardi/toy-blocks-baseline-v1", "VLimardi/toy-blocks-position-v2v3"]'
# merge: do not pass --root, it would load every source from the same folder
export HF_USER=VLimardi; source toy_blocks/env.sh
TFS='{"brightness": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"brightness": [0.8, 1.2]}}, "contrast": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"contrast": [0.8, 1.2]}}, "saturation": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"saturation": [0.5, 1.5]}}, "hue": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"hue": [-0.05, 0.05]}}, "sharpness": {"weight": 1.0, "type": "SharpnessJitter", "kwargs": {"sharpness": [0.5, 1.5]}}}'
TRAIN_WANDB=false TRAIN_STEPS=100000 TRAIN_VIDEO_BACKEND=pyav TRAIN_WORKERS=8 \
  train_one toy-blocks-all3 toy-blocks-act-all3-aug \
  --dataset.image_transforms.enable=true --dataset.image_transforms.tfs="$TFS"
bash toy_blocks/run_eval.sh outputs/train/toy-blocks-act-all3-aug/checkpoints/last/pretrained_model all3-aug-evaluation
```

(`--dataset.image_transforms.tfs.affine.weight=0` is rejected by the parser,
hence the full `tfs` dict.)

Possible next runs: action chunk 100 (ACT paper default), temporal ensembling,
100k training steps (LeRobot reference; v2+v3 only saw its data ~1.7 times).

Not yet on Hugging Face: v2+v3 dataset, v2 and v2+v3 models, today's logs and
videos (need `hf auth login` on `vmlab831`).
