# Toy Blocks Collection: results and where to see them

Status 19 Dec 2026, 21:10. Details and commands: `toy_blocks/README.md`.

## 1. Data collection

| Dataset | Attempts → saved demos | Frames | Block layout | Lighting | Coverage |
|---|---|---|---|---|---|
| `toy-blocks-baseline-v1` | 100 → 65 | 157,625 | course default (wrong for the test) | default | positions 0/12 cells |
| `toy-blocks-position-v2` | 64 → 47 | 113,975 | test layout, ±3 cm | narrow (4,530–5,436) | positions 12/12, lighting 2/9 |
| v3 (appended to v2) | 64 → 49 | 118,825 | test layout, ±5 cm | full test range (2,500–8,000, 3,000–6,500 K) | |
| `toy-blocks-position-v2v3` | v2 + v3 = 96 | 232,800 | | | positions 12/12 (±3 and ±5 cm specs), lighting 9/9 |
| `toy-blocks-all3` | baseline + v2 + v3 = 161 | 390,425 | | | |

Only successful attempts are saved. All demos are 60 fps, ~40 s each.

**Where to see it**

| What | Where | Public? |
|---|---|---|
| Baseline data | https://huggingface.co/datasets/VLimardi/toy-blocks-baseline-v1 | yes |
| v2 data | https://huggingface.co/datasets/VLimardi/toy-blocks-position-v2 | yes |
| Watch episodes in the browser | https://huggingface.co/spaces/lerobot/visualize_dataset, enter `VLimardi/toy-blocks-position-v2` | yes |
| v2+v3 and all3 data | 5090 server `vmlab831`: `~/physical-ai26-course-project/datasets/VLimardi/` | not uploaded yet |
| Coverage results and figures (`store.py verify`) | baseline, v2: HF `VLimardi/toy-blocks-results` → `stores/`; v2v3: 5090 `stores/toy-blocks-position-v2v3/` | private / server only |

## 2. Evaluation (official: 50 trials, seed 42, same trials for every model)

| Model | Training | Result |
|---|---|---|
| Baseline | 65 demos, 50k steps | **0/50** |
| v2 | 47 demos, 50k steps | **12/50 (24%)** |
| v2, re-plan every 10 steps | same model | 0/28, stopped early |
| v2+v3 | 96 demos, 50k steps | **13/50 (26%)** |
| **all3 + image augmentation** | 161 demos, 100k steps | **17/50 (34%), best so far** |

What the videos show:

- **All or nothing.** v2: 36 trials 0 blocks in the box, 2 trials 2 blocks, 12 trials all 3. v2+v3: 37 with 0, 13 with 3.
- **The first grasp (green bridge) is the bottleneck.** The gripper lands a few cm off, nudges or turns the bridge, then hovers until the 60 s timeout. No demo shows a recovery.
- **all3 + augmentation is the best model: 17/50.** It solved 8 trials no earlier model solved (0, 3, 10, 11, 16, 22, 25, 38) and lost 5 that v2+v3 solved (12, 20, 26, 27, 44). 24 trials were never solved by any model. It changed data, augmentation and training length at once, so the gain cannot be pinned on one of them.
- By lighting, all3 gained most in dark (5/14, vs v2 1/14 and v2+v3 3/14) and bright light (5/14, vs 3/14 and 3/14); medium stayed 7/22.
- **v2+v3 alone barely helped** (12 → 13). Dark light 1/14 → 3/14, cool 2/13 → 4/13, medium 8/22 → 7/22. These are small numbers per group.

**Where to see it**

| What | Where | Public? |
|---|---|---|
| Baseline evaluation log, per-trial log, 50 videos | HF `VLimardi/toy-blocks-results` → `logs/`, `rollout_logs/`, `rollout_videos/` | private |
| v2 per-trial log and 50 videos | 5090: `outputs/rollout/20261219-124335.jsonl`, `outputs/rollout_videos/20261219-124335/` | server only |
| v2 re-plan 10 | 5090: `outputs/rollout/20261219-133039.jsonl`, `outputs/rollout_videos/20261219-133039/` | server only |
| v2+v3 per-trial log and 50 videos | 5090: `outputs/rollout/20261219-144139.jsonl`, `outputs/rollout_videos/20261219-144139/` | server only |
| all3 + aug per-trial log and 50 videos | 5090: `outputs/rollout/20261219-193034.jsonl`, `outputs/rollout_videos/20261219-193034/` | server only |
| Selected clips (v2 test, re-plan 10, v3 demos) | Vincent's PC: `D:\uni\Homework\physicalAI\final-project\demo_videos\` | local |
| Training and evaluation logs | 5090: `toy_blocks/logs/` | server only |

All 5090 paths are inside `~/physical-ai26-course-project/`. Videos are named `epNNN_succeeded.mp4` or `epNNN_failed.mp4` (front camera left, wrist camera right). Each line of a `.jsonl` log holds one trial: success or failure, block positions, lighting, instruction.

Count blocks in the box for a whole run:
`.venv-sim/bin/python toy_blocks/blocks_in_box.py outputs/rollout_videos/<timestamp>/*.mp4`

## 3. Report figures (`toy_blocks/figures/`)

- `training_loss.png`: training loss of v2, v2+v3 and all3 + aug, vs step and vs passes over the data
  (`toy_blocks/plot_training_loss.py`, from the `lerobot-train` logs; the baseline log is in the private results repo).
- `rollout_trial0_v2_vs_all3.png`: same trial 0, all3 + aug succeeds, v2 turns the green bridge and stalls.
- `rollout_all3_failure_trial1.png`: typical all3 failure: the bridge is turned at the first grasp, then the arm hovers.
  (`toy_blocks/rollout_screenshots.py`, 6 evenly spaced front-camera frames per video.)

## 4. Still to do

- Upload v2+v3 and all3 data, the v2, v2+v3 and all3 models, logs and videos to Hugging Face (needs `hf auth login` on the 5090), and make `toy-blocks-results` public.
