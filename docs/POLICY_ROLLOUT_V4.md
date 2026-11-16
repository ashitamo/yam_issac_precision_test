# Learned-policy rollout integration (2026-11-14)

New configs `configs/act_pose_v3_batch8.json` and `configs/dp_pose_v3_batch8.json` use batch size 8 and automatically launch `tools/run_policy_rollouts.py` at epochs 10, 20, …, 100. Evaluation is asynchronous: training continues while evaluation waits for GPU capacity. Curves can therefore lag behind the current training epoch.

Each checkpoint evaluates exactly the frozen checkerboard development positions: 16 Train + 16 Val, with 4 environments per fresh process (8 batches). This is development evaluation, not the final 289-position test. GPU 1 trains; GPU 0 evaluates. A shared GPU lock serializes ACT/DP rollout workers; collection continues, and evaluation waits for at least 12000 MiB free before starting a batch.

Workers restore the checkpoint's recorded initial joint positions instead of forcing the legacy start pose. RGB and measured TCP state drive the policy; privileged peg geometry is used only for scoring. Each environment has a 60-second simulation timeout. Invalid policy actions count as task failures. Infrastructure failures have at most two attempts, preserving attempt logs; failed tasks are not retried. A watchdog terminates workers that hang after saving their final report. Checkpoint SHA256 and split digest are checked.

Per-run artifacts:

- `rollout_requests/epoch_010.json`: pending/running/completed/error and result link.
- `rollout_results/epoch_010/progress.json`: actual completed positions.
- `rollout_results/epoch_010/summary.json`: all 32 rows and separate Train/Val summaries.
- `rollout_metrics.jsonl`: completed evaluation events, separate from trainer writes.
- `rollout_runner.log`: queue worker diagnostics.

Metrics include task success, lift/insertion counts, timeouts, geometry warnings, and valid pre-insertion XY/tilt averages with missing counts. Missing alignment is never recorded as zero. Alignment is sampled at the first descending 30 Hz crossing of the nominal 3 mm pre-insertion height after lift; it is not the expert's stable alignment gate. Geometry excess remains a warning under V4.

W&B uses separate `policy-rollout` runs in the same experiment group, with `checkpoint_epoch` as the x-axis and `rollout/{all,train,val}/*` metrics. The training runs retain their optimizer-step loss curves. No curves are invented before a completed evaluation. A cloud sync failure leaves local evaluation results intact; retry with `./tools/python_lab21.sh tools/wandb_rollouts.py --run_dir <specific_run>`.

To consume existing requests manually:

```bash
./tools/python_lab21.sh tools/run_policy_rollouts.py --run_dirs outputs/<run>/act --watch --wandb
```

Place `STOP_ROLLOUT_REQUESTED` inside a model run to stop its evaluator. Training has its separate `STOP_REQUESTED` marker. A runner lock prevents duplicate consumers; after a hard container shutdown, inspect the recorded PID before removing a stale `rollout_runner.lock`.

Verification: ACT and DP each completed a two-position, one-second actual simulator smoke run under `temp/smoke/rollout_integration_20261114/`. These are integration checks and do not estimate insertion success. CPU tests cover exact 32-position coverage, duplicate/incomplete rejection, Train/Val aggregation, timeout counts, and end-to-end eight-batch request completion. Full 32-position physical evaluation has not yet completed; it will start after the first new checkpoint at epoch 10.

Old stopped training weights were deleted with user authorization: 90 checkpoint files, 33.59 GiB. The exact inventory is `outputs/reports/obsolete_training_cleanup_20261114.json`. Historical metrics and cloud curves remain; deleted old runs cannot resume from their former checkpoint paths. New training starts from scratch in `outputs/batch8_rollout_v4_c0p50_seed0_20261114_001/`, using the complete original 0.50 mm campaign (145 Train / 144 Val). Other clearances are not newly launched by this integration change.
