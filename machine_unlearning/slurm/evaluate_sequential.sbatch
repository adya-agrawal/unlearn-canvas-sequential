#!/bin/bash
#SBATCH --job-name=uc_seq_eval
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=100G
#SBATCH --time=08:00:00
#SBATCH --output=machine_unlearning/slurm/logs/uc_seq_eval_%A_%a.out
#SBATCH --error=machine_unlearning/slurm/logs/uc_seq_eval_%A_%a.err
#SBATCH --array=0-17%1

set -euo pipefail

module load anaconda3
conda activate "${CONDA_ENV:-$HOME/scratch/conda_envs/unlearn_canvas}"
export PYTHONNOUSERSITE=1
export WANDB_MODE="${WANDB_MODE:-offline}"

PROJECT_ROOT="${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}"
RESULTS_ROOT="${RESULTS_ROOT:-${PROJECT_ROOT}/machine_unlearning/results/sequential}"
EVAL_ROOT="${EVAL_ROOT:-${PROJECT_ROOT}/machine_unlearning/evaluation/eval_results/sequential}"
STYLE_CLASSIFIER="${STYLE_CLASSIFIER:-}"
OBJECT_CLASSIFIER="${OBJECT_CLASSIFIER:-}"
read -r -a SEEDS <<< "${EVAL_SEEDS:-188 288 588 688 888}"
read -r -a REQUESTS <<< "${STYLE_SEQUENCE:-Abstractionism Byzantine Cartoon Cold_Warm Ukiyoe Van_Gogh}"
read -r -a methods <<< "${METHODS:-esd salun ediff}"
stage="${EVAL_STAGE:-all}"

if [[ -z "$STYLE_CLASSIFIER" || -z "$OBJECT_CLASSIFIER" || ! -f "$STYLE_CLASSIFIER" || ! -f "$OBJECT_CLASSIFIER" ]]; then
  echo "Set STYLE_CLASSIFIER and OBJECT_CLASSIFIER to the downloaded UnlearnCanvas classifier checkpoints." >&2
  exit 2
fi

task_id="${EVAL_TASK_ID:-$SLURM_ARRAY_TASK_ID}"
method_idx=$((task_id / ${#REQUESTS[@]}))
step_idx=$((task_id % ${#REQUESTS[@]}))
method="${methods[$method_idx]}"
step=$((step_idx + 1))
theme="${REQUESTS[$step_idx]}"
step_dir=$(printf '%s/%s/step_%02d' "$RESULTS_ROOT" "$method" "$step")
case "$method" in
  esd) ckpt="$step_dir/${theme}.pth" ;;
  salun) ckpt="$step_dir/${theme}/sd_0.4.ckpt" ;;
  ediff) ckpt="$step_dir/${theme}/sd.ckpt" ;;
esac
if [[ "$stage" != score && ! -f "$ckpt" ]]; then
  echo "Checkpoint not found: $ckpt" >&2
  exit 3
fi

case "$method" in
  esd) sampler="$PROJECT_ROOT/machine_unlearning/evaluation/sampling_unlearned_models/esd.py" ;;
  salun) sampler="$PROJECT_ROOT/machine_unlearning/evaluation/sampling_unlearned_models/salun.py" ;;
  ediff) sampler="$PROJECT_ROOT/machine_unlearning/evaluation/sampling_unlearned_models/ediff.py" ;;
esac
sampler_lib="$PROJECT_ROOT/machine_unlearning/mu_erasing_concept_esd"
image_dir="$EVAL_ROOT/$method/step_$(printf '%02d' "$step")/images"
accuracy_dir="$EVAL_ROOT/$method/step_$(printf '%02d' "$step")/accuracy"
mkdir -p "$image_dir" "$accuracy_dir"

cd "$PROJECT_ROOT/machine_unlearning/evaluation"
export PYTHONPATH="$PROJECT_ROOT/machine_unlearning/evaluation:$sampler_lib:$sampler_lib/stable_diffusion:${PYTHONPATH:-}"
if [[ "$stage" == sample ]]; then
  SEEDS=("${SEEDS[$SLURM_ARRAY_TASK_ID]}")
fi
if [[ "$stage" != score ]]; then
  python "$sampler" --theme "sequential_step_${step}" --ckpt "$ckpt" --output_dir "$image_dir" --config "$sampler_lib/configs/generate_sd.yaml" --seed "${SEEDS[@]}"
fi
[[ "$stage" != sample ]] || exit 0

score_dir=$(mktemp -d "$accuracy_dir/.scoring.XXXXXX")
python quantitative/accuracy.py --input_dir "$image_dir" --output_dir "$score_dir/style" --ckpt "$STYLE_CLASSIFIER" --task style --seed "${SEEDS[@]}"
python quantitative/accuracy.py --input_dir "$image_dir" --output_dir "$score_dir/object" --ckpt "$OBJECT_CLASSIFIER" --task class --seed "${SEEDS[@]}"
mkdir -p "$accuracy_dir/style" "$accuracy_dir/object"
mv "$score_dir/style/result.pth" "$accuracy_dir/style/"
mv "$score_dir/object/result.pth" "$accuracy_dir/object/"
rmdir "$score_dir/style" "$score_dir/object" "$score_dir"

echo "Completed $method step $step ($theme): $accuracy_dir"
