# Source from the repository root in EVERY new shell (host and container):
#   source toy_blocks/env.sh
# Set HF_USER to your Hugging Face username first if you will push to the Hub.

if [ ! -f toy_blocks/env.sh ]; then
  echo "env.sh: run this from the repository root" >&2
  return 1 2>/dev/null || exit 1
fi

export HF_USER="${HF_USER:-local}"
export TASK=HCIS-ToyBlocksCollection-SingleArm-v0
export BASE_DATA=toy-blocks-baseline-v1
export IMP_DATA=toy-blocks-position-v2
export V2V3_DATA=toy-blocks-position-v2v3
export SPEC=toy_blocks/object_pose_eval_v1.ttl
export LOGS=toy_blocks/logs
mkdir -p "$LOGS"
set -o pipefail

# Same training settings for both runs. Change once here if memory allows,
# and record the change in the report.
export TRAIN_BATCH="${TRAIN_BATCH:-8}"
export TRAIN_STEPS="${TRAIN_STEPS:-10000}"
# W&B records the loss curves the report needs; run `wandb login` once first.
export TRAIN_WANDB="${TRAIN_WANDB:-true}"

train_one() {
  local data="$1" job="$2"  # extra args after these two go to lerobot-train
  if [ -e "outputs/train/$job" ]; then
    echo "outputs/train/$job already exists; choose a new job name" >&2
    return 1
  fi
  lerobot-train \
    --dataset.repo_id="$HF_USER/$data" --dataset.root="datasets/$HF_USER/$data" \
    --policy.type=act --policy.device=cuda \
    --policy.chunk_size="${TRAIN_CHUNK:-50}" --policy.n_action_steps="${TRAIN_CHUNK:-50}" \
    --policy.push_to_hub=false \
    --batch_size="$TRAIN_BATCH" --num_workers="${TRAIN_WORKERS:-4}" --dataset.video_backend="${TRAIN_VIDEO_BACKEND:-torchcodec}" --steps="$TRAIN_STEPS" --save_freq=5000 \
    --eval_freq=0 --seed=7 --wandb.enable="$TRAIN_WANDB" --wandb.project=toy-blocks \
    --output_dir="outputs/train/$job" --job_name="$job" "${@:3}"
}

echo "HF_USER=$HF_USER TASK=$TASK BASE_DATA=$BASE_DATA IMP_DATA=$IMP_DATA V2V3_DATA=$V2V3_DATA"
echo "TRAIN_BATCH=$TRAIN_BATCH TRAIN_STEPS=$TRAIN_STEPS TRAIN_WANDB=$TRAIN_WANDB  logs -> $LOGS"
