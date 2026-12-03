# SalUn sequential unlearning results (PACE ICE)

Run by Adi on PACE ICE from commit e4c4c87, with no code changes.

- Training: `machine_unlearning/slurm/train_sequential.sbatch`, SalUn (mask threshold 0.4, xattn). Order: Abstractionism → Byzantine → Cartoon → Cold_Warm → Ukiyoe → Van_Gogh. Each variant starts from compvis.ckpt. Anchor reference = original, retain set = wide.
  - anchor: anchor 0.5 / replay 0 (job 7483082)
  - replay: anchor 0 / replay 0.5 (job 7483083)
  - both: anchor 0.5 / replay 0.5 (job 7483084)
- Evaluation: `submit_sequential.sh` with `EVAL_ONLY=1 PARALLEL_EVAL=1`, seeds 188 288 588 688 888, UnlearnCanvas style50 / style50_cls classifiers. The only change from the defaults is the GPU pool (A100/L40S/H100/H200/Blackwell instead of H100 only).
- Tables: `eval_results/sequential_<variant>/salun_<variant>.csv` (made with `quantitative/summarize_sequential.py`). Raw scores: `eval_results/sequential_<variant>/salun/step_NN/accuracy/{style,object}/result.pth`.
- Evidence: `evidence/` holds the Slurm job history (sacct), training and eval logs, the checkpoint listing (18 checkpoints), the git commit, pip freeze, and the submit script.

- Samples: `samples/` holds 60 eval images (seed 188): each variant at steps 1 and 6, for 3 erased styles plus 2 control styles, on Dogs and Horses. `figures/salun_samples_{Dogs,Horses}.jpg` show them as labelled grids.

Status: all 3 variants complete. 18/18 checkpoints trained; 90/90 seed jobs and 18/18 scoring jobs finished with no failures.

## Results (UA = unlearning accuracy on erased styles, RA = retained accuracy)

| Variant | RA T1 | RA T6 | UA at T6 (Abs / Byz / Cart / CW / Uki / VG) |
|---|---|---|---|
| anchor (0.5 / 0) | 92.22 | 90.55 | 43 / 41 / 26 / 23 / 47 / 17 |
| replay (0 / 0.5) | 88.33 | 86.49 | 100 / 95 / 94 / 91 / 58 / 9 |
| both (0.5 / 0.5) | 92.16 | 88.13 | 100 / 100 / 85 / 87 / 59 / 12 |

The per-step tables are in `eval_results/sequential_<variant>/salun_<variant>.csv`.
