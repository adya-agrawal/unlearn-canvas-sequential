#!/bin/bash
set -euo pipefail
variant=${1:-baseline}
default_methods='salun ediff'
[[ $# != 0 ]] || default_methods='esd salun ediff'
anchor=0 replay=0 reference=original retain=wide
case "$variant" in
  baseline) ;;
  anchor) anchor=0.5 ;;
  replay) replay=0.5 ;;
  both) anchor=0.5 replay=0.5 ;;
  previous) anchor=0.5 replay=0.5 reference=previous ;;
  narrow) anchor=0.5 replay=0.5 retain=narrow ;;
  weights) anchor=0.5 replay=0.5 retain=weights ;;
  *) echo 'Use baseline, anchor, replay, both, previous, narrow, or weights.' >&2; exit 2 ;;
esac
default_sequence='Abstractionism Byzantine Cartoon Cold_Warm Ukiyoe Van_Gogh'
export STYLE_SEQUENCE="${STYLE_SEQUENCE:-$default_sequence}" METHODS="${METHODS:-$default_methods}"
read -r -a requests <<< "$STYLE_SEQUENCE"
read -r -a methods <<< "$METHODS"
export EVAL_SEEDS="${EVAL_SEEDS:-188 288 588 688 888}"
read -r -a seeds <<< "$EVAL_SEEDS"
export ANCHOR_WEIGHT="${ANCHOR_WEIGHT:-$anchor}" REPLAY_WEIGHT="${REPLAY_WEIGHT:-$replay}"
export ANCHOR_REFERENCE="$reference" RETAIN_SET="$retain"
if [[ "$STYLE_SEQUENCE" != "$default_sequence" || "$ANCHOR_WEIGHT" != "$anchor" || "$REPLAY_WEIGHT" != "$replay" ]]; then
  : "${RUN_NAME:?Set a distinct RUN_NAME for a custom sequence or weights}"
fi
run_name="${RUN_NAME:-sequential${1:+_$variant}}"
export PROJECT_ROOT="${PROJECT_ROOT:-$PWD}"
export BASE_CKPT="${BASE_CKPT:-$PROJECT_ROOT/machine_unlearning/ckpts/compvis/style50/compvis.ckpt}"
export RESULTS_ROOT="${RESULTS_ROOT:-$PROJECT_ROOT/machine_unlearning/results/$run_name}"
export EVAL_ROOT="${EVAL_ROOT:-$PROJECT_ROOT/machine_unlearning/evaluation/eval_results/$run_name}"
: "${STYLE_CLASSIFIER:?Set STYLE_CLASSIFIER to the style classifier checkpoint}"
: "${OBJECT_CLASSIFIER:?Set OBJECT_CLASSIFIER to the object classifier checkpoint}"
export STYLE_CLASSIFIER OBJECT_CLASSIFIER
cd "$PROJECT_ROOT"
slurm=machine_unlearning/slurm
mkdir -p "$slurm/logs"
completed_jobs() {
  local id state
  local -a ids
  IFS=: read -r -a ids <<< "$1"
  for id in "${ids[@]}"; do
    state=$(sacct -X -n -P -j "$id" -o State | sort -u) || return 1
    [[ "$state" == COMPLETED ]] || return 1
  done
}
submit_job() (
  local job errors output i dropped
  local -a args=("$@")
  errors=$(mktemp)
  trap 'rm -f "$errors"' EXIT
  while ! job=$(sbatch "${args[@]}" 2>"$errors"); do
    output=$(<"$errors")
    if [[ "$output" == *QOSMaxSubmitJobPerUserLimit* ]]; then
      echo 'ICE submit limit reached. Retrying in 60 seconds.' >&2
      sleep 60
    elif [[ "$output" == *[Dd]ependency* ]]; then
      dropped=0
      for i in "${!args[@]}"; do
        if [[ "${args[$i]}" == --dependency=afterok:* ]] && completed_jobs "${args[$i]#--dependency=afterok:}"; then
          unset 'args[i]'
          dropped=1
        fi
      done
      (( dropped )) || { printf '%s\n' "$output" >&2; return 1; }
    else
      printf '%s\n' "$output" >&2
      return 1
    fi
  done
  cat "$errors" >&2
  printf '%s\n' "$job"
)
if [[ ${PARALLEL_EVAL:-0} == 1 ]]; then
  if [[ -n ${EVAL_ARRAY:-} ]]; then
    echo 'Use EVAL_STEPS (space-separated, one-based) with PARALLEL_EVAL.' >&2
    exit 2
  fi
  for selected_step in ${EVAL_STEPS:-}; do
    if [[ ! "$selected_step" =~ ^[1-9][0-9]*$ ]] || (( selected_step > ${#requests[@]} )); then
      echo "Invalid EVAL_STEPS value: $selected_step" >&2
      exit 2
    fi
  done
fi
dependencies=()
for method_idx in "${!methods[@]}"; do
  method="${methods[$method_idx]}"
  case "$method" in
    esd) [[ "$variant" == baseline ]] || { echo 'Use salun or ediff for loss variants.' >&2; exit 2; } ;;
    salun|ediff) ;;
    *) echo "Unknown method: $method" >&2; exit 2 ;;
  esac
  dependency=''
  job=''
  for step in "${!requests[@]}"; do
    step_number=$((step + 1))
    if [[ ${EVAL_ONLY:-0} != 1 ]]; then
      job=$(METHOD="$method" STEP="$step_number" submit_job --parsable ${dependency:+--dependency="$dependency"} "$slurm/train_sequential.sbatch")
      job=${job%%;*}
      dependency="afterok:$job"
      echo "Submitted $method step $step_number as $job"
    fi
    if [[ ${PARALLEL_EVAL:-0} == 1 && ( -z ${EVAL_STEPS:-} || " $EVAL_STEPS " == *" $step_number "* ) ]]; then
      task_id=$((method_idx * ${#requests[@]} + step))
      samples=$(EVAL_STAGE=sample EVAL_TASK_ID="$task_id" submit_job --parsable ${dependency:+--dependency="$dependency"} --job-name=uc_seq_sample --array="0-$((${#seeds[@]} - 1))" --time=03:00:00 "$slurm/evaluate_sequential.sbatch")
      score=$(EVAL_STAGE=score EVAL_TASK_ID="$task_id" submit_job --parsable --dependency="afterok:${samples%%;*}" --job-name=uc_seq_score --array="$task_id" --time=01:00:00 "$slurm/evaluate_sequential.sbatch")
      echo "Submitted $method step $step_number seed array $samples and score $score"
    fi
  done
  [[ -z "$job" ]] || dependencies+=("$job")
done
[[ ${PARALLEL_EVAL:-0} != 1 ]] || exit 0
dependency=''
if [[ ${EVAL_ONLY:-0} != 1 ]]; then
  dependency="afterok:$(IFS=:; echo "${dependencies[*]}")"
fi
last_task=$((${#methods[@]} * ${#requests[@]} - 1))
job=$(submit_job --parsable ${dependency:+--dependency="$dependency"} --array="${EVAL_ARRAY:-0-$last_task%1}" "$slurm/evaluate_sequential.sbatch")
echo "Submitted evaluation array as $job"
