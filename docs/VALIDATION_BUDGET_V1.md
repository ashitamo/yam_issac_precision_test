# Validation wall-time budget

New ACT/DP pose configs (including batch8) enable `training.validation_budget`:

```json
{
  "max_fraction": 0.05,
  "subset_samples": 512,
  "full_every_epochs": 20,
  "estimate_margin": 1.25
}
```

The budget measures cumulative training and validation wall time. Validation receives at most the available credit `training_seconds * 0.05 / 0.95 - validation_seconds`. Training timing includes DataLoader work and optimizer updates; validation timing includes loading, forward/loss, worker startup/teardown and device synchronization. Setup, logging and checkpoint writes do not generate validation credit. This is the whole-run ratio `V/(T+V)`, not a claim that each full-validation epoch individually spends less than5% validating. Rollout remains separate and is not included in this budget.

Each ordinary epoch attempts a fixed512-window validation subset. Sampling first distributes windows across Val episodes and then across temporal bins, using its own seeded RNG. The selected indices, grid IDs, split digest and immutable dataset signature are written to `validation_subset.json` and checked on resume. Small subsets are trend monitors, not full-dataset scores or rollout success estimates. If the entire Val dataset is smaller than512, visiting it all is labeled full validation.

Full validation is requested every20 epochs and at the final epoch. Its estimated time comes conservatively from measured seconds per sample with a1.25 safety margin. It runs only when credit is sufficient; requests remain pending otherwise. Mid-run full validation also reserves estimated end-of-run budget for the final full check. If credit cannot cover an ordinary subset, validation is skipped. Final full validation is never forced unconditionally past the budget: a short or unexpectedly slow run can end with `final_validation_pending=true` and `final_full_validation_completed=false`. Training completion must not be interpreted as final evaluation certification in that case.

A running batch or DataLoader call cannot be preempted safely. Before each new batch the validator checks remaining credit, reserving1.5 times the last measured batch time. An unexpectedly slow batch, startup or worker teardown can still exceed the target. Actual time is always charged, `over_budget` is explicitly reported, and future validation waits until training repays the overrun. Thus5% is an enforced scheduling target with measured overrun reporting, not a mathematically impossible hard real-time guarantee under arbitrary stalls. An interrupted epoch does not launch validation; it saves the cursor and budget ledger for resume.

Separate metrics and selection:

- `val_subset/loss`: completed/partial fixed-subset monitoring, with sample counts.
- `val_full/loss`: only a completed pass over all available Val windows.
- `val_full_partial/loss`: a budget-limited full attempt; never used to choose `best_val.pt`.
- `val_skipped`: reason recorded; missing validation is never logged as loss0.
- `validation_budget/validation_fraction`: actual cumulative ratio, alongside target, credit and overrun flag.
- `best_subset.pt`: selected only from complete, comparable subset passes.
- `best_val.pt`: selected only from complete full passes; `best_val_loss` stays null until one exists.

Fixed model-noise seeds are retained, and validation does not consume training RNG. Checkpoints store cumulative training/validation seconds, measured cost, pending full request, last completed full epoch and subset-best loss. This state and the fixed subset survive mid-epoch resume. Validation losses of different scopes are not compared with each other.

Using the previous observed baseline552s training/354s full validation per epoch and~2.1s per512-window subset, a100-epoch scheduling test completes full passes at20/40/60/80/100 and spends~3.4% validating. This is a measured-input scheduler simulation, not a new100-epoch training result. Batch size or hardware changes are accounted for by new observed times rather than assuming these costs remain fixed.

`tools/wandb_metrics.py` automatically exports the distinct event names; summaries include actual validation fraction, target, last full epoch and pending status. Existing finished logs/checkpoints are unchanged. Configs without `validation_budget` retain their legacy per-epoch validation path. Existing runs cannot silently resume with the new config/source; use a new run directory. This change does not alter batches, model architecture, data split, physical settings or rollout point counts, and does not start another full training campaign.

Tests: `unit_test/unittest_validation_budget.py` covers budget/overrun math, measured100-epoch scheduling, deferred full/reserved final passes, deterministic stratified indices, interrupted validation, and actual ACT/DP subset/full checkpoint separation across resume. Existing training and pose tests are run as regression checks. Logs live under `temp/test_logs/validation_budget_20261116.log`.
