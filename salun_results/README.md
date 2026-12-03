# SalUn sequential unlearning results (PACE ICE)

Run by Adi on PACE ICE from commit e4c4c87, with no code changes.

- Training: `machine_unlearning/slurm/train_sequential.sbatch`, SalUn (mask threshold 0.4, xattn). Order: Abstractionism → Byzantine → Cartoon → Cold_Warm → Ukiyoe → Van_Gogh. Each variant starts from compvis.ckpt. Anchor reference = original, retain set = wide.
  - anchor: anchor 0.5 / replay 0 (job 7483082)
  - replay: anchor 0 / replay 0.5 (job 7483083)
  - both: anchor 0.5 / replay 0.5 (job 7483084)
- Evaluation: `submit_sequential.sh` with `EVAL_ONLY=1 PARALLEL_EVAL=1`, seeds 188 288 588 688 888, UnlearnCanvas style50 / style50_cls classifiers. The only change from the defaults is the GPU pool (A100/L40S/H100/H200/Blackwell instead of H100 only).
- Tables: `eval_results/sequential_<variant>/salun_<variant>.csv` (made with `quantitative/summarize_sequential.py`). Raw scores: `eval_results/sequential_<variant>/salun/step_NN/accuracy/{style,object}/result.pth`.
- Evidence: `evidence/` holds the Slurm job history (sacct), training and eval logs, the checkpoint listing (18 checkpoints), the git commit, pip freeze, and the submit script.

Status: anchor and replay are complete. `both` is still being evaluated.
