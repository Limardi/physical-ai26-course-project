#!/usr/bin/env bash
# Round 2 recording with the blocks at the evaluation layout (toy_blocks/collection_eval_positions_v1.json).
# Same settings as the baseline recording except the start positions: 4 envs, seed 7, headless, cameras.
# Run inside the simulator container:  bash toy_blocks/run_record_positions.sh [num_attempts]
set -o pipefail
cd "$(dirname "$0")/.."  # repository root (container /workspace/physicalai or a host clone)
export HF_USER="${HF_USER:-VLimardi}"
source toy_blocks/env.sh
attempts="${1:-64}"
python toy_blocks/generate_positions.py --config toy_blocks/collection_eval_positions_v1.json --execute-sim -- \
  --task "$TASK" --num_envs 4 --num_demos "$attempts" --seed 7 \
  --device cuda --enable_cameras --headless \
  --record --use_lerobot_recorder --lerobot_dataset_repo_id "$HF_USER/$IMP_DATA" \
  2>&1 | tee "$LOGS/improved-recording.txt"
