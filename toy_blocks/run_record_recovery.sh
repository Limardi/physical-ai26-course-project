#!/usr/bin/env bash
# Recovery recording: same block layout and lighting as v3 (collection_eval_positions_v3.json), but the
# teacher misses the green bridge on purpose and re-grasps it (toy_blocks/recovery_state_machine.py).
# Writes a new dataset toy-blocks-recovery (successful episodes only). Seed 13 (v2 7, v3 11).
# Usage: bash toy_blocks/run_record_recovery.sh [num_attempts]
set -o pipefail
cd "$(dirname "$0")/.."
export HF_USER="${HF_USER:-VLimardi}"
source toy_blocks/env.sh
attempts="${1:-64}"
if [ -e "datasets/$HF_USER/toy-blocks-recovery" ]; then
  echo "[run_record_recovery] datasets/$HF_USER/toy-blocks-recovery exists; move it away first" >&2; exit 1
fi
python toy_blocks/generate_positions.py --config toy_blocks/collection_eval_positions_v3.json --execute-sim --recovery -- \
  --task "$TASK" --num_envs 4 --num_demos "$attempts" --seed 13 \
  --device cuda --enable_cameras --headless \
  --record --use_lerobot_recorder --lerobot_dataset_repo_id "$HF_USER/toy-blocks-recovery" \
  2>&1 | tee "$LOGS/recovery-recording.txt"
