#!/bin/bash
# Submit SalUn sequential unlearning on PACE ICE as 3 jobs (anchor, replay, both).
# Each job runs all 6 steps back to back on one GPU, calling the repo's own
# machine_unlearning/slurm/train_sequential.sbatch unchanged for every step.
# Resumable: a rerun skips steps whose mask/checkpoint already exist.
# Run on the login node after pace_setup.sh:  bash ~/scratch/pace_submit_salun_chained.sh
set -euo pipefail

S="$HOME/scratch"
REPO="$S/unlearn-canvas-sequential"
GPUS='A40|A100-40GB|A100-80GB|L40S|HX00|gpu-rtxpro-blackwell'   # >=40 GB NVIDIA GPUs

[[ -f "$S/unlearncanvas-assets/diffusion/compvis/compvis.ckpt" && \
   -f "$REPO/data/quick-canvas-benchmark/Abstractionism/Architectures/1.jpg" ]] \
  || { echo "Run pace_setup.sh first (checkpoint or dataset missing)." >&2; exit 2; }
cd "$REPO"
mkdir -p machine_unlearning/slurm/logs

for variant in anchor replay both; do
  case "$variant" in
    anchor) aw=0.5 rw=0 ;;
    replay) aw=0   rw=0.5 ;;
    both)   aw=0.5 rw=0.5 ;;
  esac
  job=$(sbatch --parsable --job-name="salun_${variant}" \
    --gres=gpu:1 -C "$GPUS" --time=08:00:00 --mem=64G --cpus-per-task=4 \
    --output="machine_unlearning/slurm/logs/salun_${variant}_%j.out" \
    --error="machine_unlearning/slurm/logs/salun_${variant}_%j.err" \
    --export=ALL,VARIANT="$variant",AW="$aw",RW="$rw",S="$S",REPO="$REPO" \
    --wrap='set -euo pipefail
export PROJECT_ROOT="$REPO" BASE_CKPT="$S/unlearncanvas-assets/diffusion/compvis/compvis.ckpt"
export CONDA_ENV="$S/conda_envs/salun" HF_HOME="$S/hf_home" WANDB_MODE=offline
export STYLE_SEQUENCE="Abstractionism Byzantine Cartoon Cold_Warm Ukiyoe Van_Gogh"
export ANCHOR_REFERENCE=original RETAIN_SET=wide ANCHOR_WEIGHT="$AW" REPLAY_WEIGHT="$RW"
export RESULTS_ROOT="$REPO/machine_unlearning/results/sequential_$VARIANT"
export SLURM_SUBMIT_DIR="$REPO"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for STEP in 1 2 3 4 5 6; do
  export STEP METHOD=salun
  echo "[$(date "+%F %T")] $VARIANT step $STEP start"
  bash "$REPO/machine_unlearning/slurm/train_sequential.sbatch"
  echo "[$(date "+%F %T")] $VARIANT step $STEP DONE"
done
find "$RESULTS_ROOT" -name sd_0.4.ckpt | sort')
  echo "$variant -> job $job"
done
echo
echo "Watch:  squeue -u \$USER -o '%.10i %.18j %.8T %.10M %.20R'"
echo "Logs:   $REPO/machine_unlearning/slurm/logs/salun_<variant>_<jobid>.out"
