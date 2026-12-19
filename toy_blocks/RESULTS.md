# Toy Blocks Collection: results and where to see them

Status 20 Dec 2026, 06:30. Details and commands: `toy_blocks/README.md`.

## 1. Data collection

| Dataset | Attempts → saved demos | Frames | Block layout | Lighting | Coverage |
|---|---|---|---|---|---|
| `toy-blocks-baseline-v1` | 100 → 65 | 157,625 | course default (wrong for the test) | default | positions 0/12 cells |
| `toy-blocks-position-v2` | 64 → 47 | 113,975 | test layout, ±3 cm | narrow (4,530–5,436) | positions 12/12, lighting 2/9 |
| v3 (appended to v2) | 64 → 49 | 118,825 | test layout, ±5 cm | full test range (2,500–8,000, 3,000–6,500 K) | |
| `toy-blocks-position-v2v3` | v2 + v3 = 96 | 232,800 | | | positions 12/12 (±3 and ±5 cm specs), lighting 9/9 |
| `toy-blocks-all3` | baseline + v2 + v3 = 161 | 390,425 | | | |
| `toy-blocks-recovery` | 64 → 63 | 166,635 | as v3 | as v3 | recovery demos: scripted miss of the green bridge, then re-grasp |
| `toy-blocks-all3-rec` | all3 + recovery = 224 | 557,060 | | | |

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
| all3 + image augmentation | 161 demos, 100k steps, chunk 50 | **17/50 (34%)** |
| all3 + aug, 50k-step checkpoint | same run, halfway | 0/50 |
| all3 + aug + temporal ensembling (0.01) | same model, predict every step | 3/50 (6%) |
| **all3 + aug, chunk 100** | 161 demos, 100k steps, chunk 100 | **46/50 (92%), best** |
| all3 + aug, chunk 100, re-plan every 50 | same model | 42/50 (84%) |
| all3 + recovery + aug | 224 demos, 100k steps, chunk 50 | 10/50 (20%) |

Each row after all3 + aug changes one thing relative to it (same data, augmentation, steps and seed unless stated).

What the videos show:

- **Chunk 100 is the decisive change: 17/50 → 46/50.** Same data and training; the policy executes 100 actions (1.67 s) per prediction instead of 50. It solved all 17 trials the chunk-50 model solved plus 29 more. It is strong in every lighting bin (dark 13/14, medium 21/22, bright 12/14; warm 21/23, neutral 13/14, cool 12/13). Of its 4 failures (trials 13, 20, 28, 35), 3 end with no block in the box and 1 with two.
- **Predicting more often hurts.** Temporal ensembling 3/50 (the arm stalls next to the bridge); re-planning every 10 steps (v2) 0/28; the chunk-100 model re-planning every 50 steps 42/50 vs 46/50 with full chunks. Successive predictions disagree, and averaging or switching between them cancels the motion; the policy works best when it commits to a long plan.
- **No overfitting:** the 50k checkpoint of all3 + aug scores 0/50, the 100k checkpoint 17/50.
- **Recovery demos fixed the first grasp but created a new failure.** all3 + recovery put the green bridge in the box in 46/50 trials (36 failures end with exactly the green block boxed), but then it carries the blue block above the box and never releases it until the timeout. Overall 10/50, below 17/50. The recovery demos also contain the deliberate miss in the action labels (the recorder stores executed actions); a clean-label DART variant would avoid that.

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
| all3 + aug + ensembling | 5090: `outputs/rollout/20261219-215402.jsonl`, `outputs/rollout_videos/20261219-215402/` | server only |
| all3 + aug, 50k checkpoint | 5090: `outputs/rollout/20261220-011619.jsonl`, `outputs/rollout_videos/20261220-011619/` | server only |
| **all3 + aug, chunk 100** | 5090: `outputs/rollout/20261220-011544.jsonl`, `outputs/rollout_videos/20261220-011544/` | server only |
| all3 + aug, chunk 100, re-plan 50 | 5090: `outputs/rollout/20261220-042816.jsonl`, `outputs/rollout_videos/20261220-042816/` | server only |
| all3 + recovery + aug | 5090: `outputs/rollout/20261220-041718.jsonl`, `outputs/rollout_videos/20261220-041718/` | server only |
| All 50 videos of all3 + aug, chunk 100, and recovery | Vincent's PC: `demo_videos\all3_aug_test\`, `all3_aug_chunk100_test\`, `all3_recovery_test\` | local |
| Selected clips (v2 test, re-plan 10, v3 demos) | Vincent's PC: `D:\uni\Homework\physicalAI\final-project\demo_videos\` | local |
| Training and evaluation logs | 5090: `toy_blocks/logs/` | server only |

All 5090 paths are inside `~/physical-ai26-course-project/`. Videos are named `epNNN_succeeded.mp4` or `epNNN_failed.mp4` (front camera left, wrist camera right). Each line of a `.jsonl` log holds one trial: success or failure, block positions, lighting, instruction.

Count blocks in the box for a whole run:
`.venv-sim/bin/python toy_blocks/blocks_in_box.py outputs/rollout_videos/<timestamp>/*.mp4`

## 3. Report figures (`toy_blocks/figures/`)

- `training_loss.png`: training loss of v2, v2+v3, all3 + aug, chunk 100 and all3 + recovery, vs step and vs passes over the data
  (`toy_blocks/plot_training_loss.py`, from the `lerobot-train` logs; the baseline log is in the private results repo).
- `rollout_trial0_v2_vs_all3.png`: same trial 0, all3 + aug succeeds, v2 turns the green bridge and stalls.
- `rollout_all3_failure_trial1.png`: typical all3 failure: the bridge is turned at the first grasp, then the arm hovers.
- `rollout_50k_vs_chunk100_trial1.png`: trial 1, the 50k checkpoint hovers next to the bridge; chunk 100 boxes all three blocks in 38 s.
- `rollout_te_vs_plain_trial2.png`: trial 2, the plain model succeeds; with temporal ensembling the arm stalls.
- `rollout_recovery_trial1.png`: the recovery model boxes the green bridge, then holds the blue block above the box until the timeout.
  (`toy_blocks/rollout_screenshots.py`, 6 evenly spaced front-camera frames per video.)

## 4. Still to do

- Upload v2+v3, all3 and recovery data, the models (best: `outputs/train/toy-blocks-act-all3-aug-chunk100/checkpoints/last/pretrained_model`), logs and videos to Hugging Face (needs `hf auth login` on the 5090), and make `toy-blocks-results` public.
