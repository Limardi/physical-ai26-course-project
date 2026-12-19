#!/usr/bin/env bash
# Round 3 recording: blocks at the evaluation layout with wider +/-5 cm offsets and the evaluation's
# full lighting range (toy_blocks/collection_eval_positions_v3.json). The new episodes are appended
# (--resume) to a copy of v2 named toy-blocks-position-v2v3, so that copy trains the v2+v3 model.
# v2 itself is left untouched. Seed 11 (v2 used 7) so the samples differ from v2.
# Run inside the simulator container:  bash toy_blocks/run_record_v3.sh [num_attempts]
set -o pipefail
cd "$(dirname "$0")/.."  # repository root (container /workspace/physicalai or a host clone)
export HF_USER="${HF_USER:-VLimardi}"
source toy_blocks/env.sh
attempts="${1:-64}"
src="datasets/$HF_USER/$IMP_DATA"
dst="datasets/$HF_USER/$V2V3_DATA"
if [ ! -f "$src/meta/info.json" ]; then
  echo "[run_record_v3] $src missing; download v2 first" >&2; exit 1
fi
if [ ! -e "$dst" ]; then
  cp -r "$src" "$dst"
fi
existing=$(python -c "import json; print(json.load(open('$dst/meta/info.json'))['total_episodes'])")
echo "[run_record_v3] $dst has $existing episodes; adding up to $attempts attempts"
python toy_blocks/generate_positions.py --config toy_blocks/collection_eval_positions_v3.json --execute-sim -- \
  --task "$TASK" --num_envs 4 --num_demos "$((existing + attempts))" --seed 11 \
  --device cuda --enable_cameras --headless \
  --record --use_lerobot_recorder --resume --lerobot_dataset_repo_id "$HF_USER/$V2V3_DATA" \
  2>&1 | tee "$LOGS/v3-recording.txt"
