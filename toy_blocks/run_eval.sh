#!/usr/bin/env bash
# Official evaluation: 50 trials, seed 42, the course's eval file, one MP4 per trial.
# Run inside the simulator container:  bash toy_blocks/run_eval.sh <checkpoint pretrained_model dir> <log name> [action horizon]
# The optional action horizon re-plans every N steps instead of every 50 (rollout.py --policy_action_horizon).
# Example: bash toy_blocks/run_eval.sh outputs/train/toy-blocks-act-baseline-v1/checkpoints/last/pretrained_model baseline-evaluation
set -o pipefail
cd "$(dirname "$0")/.."  # repository root (container /workspace/physicalai or a host clone)
export HF_USER="${HF_USER:-VLimardi}"
source toy_blocks/env.sh
ckpt="$1"
name="${2:?usage: run_eval.sh <checkpoint dir> <log name> [action horizon]}"
horizon=()
if [ -n "$3" ]; then horizon=(--policy_action_horizon "$3"); fi
if [ ! -f "$ckpt/model.safetensors" ]; then
  echo "[run_eval] no checkpoint at $ckpt; not evaluating" | tee "$LOGS/$name.txt"
  exit 1
fi
python toy_blocks/rollout_video.py -- --task eval/toy_blocks_collection_eval.py \
  --policy_type lerobot-act --policy_checkpoint_path "$ckpt" \
  --device cuda --enable_cameras --headless --num_envs 1 \
  --eval_rounds 50 --seed 42 "${horizon[@]}" \
  2>&1 | tee "$LOGS/$name.txt"
