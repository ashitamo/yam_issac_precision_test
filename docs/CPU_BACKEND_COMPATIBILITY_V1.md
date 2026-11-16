# CPU PhysX compatibility probe — 2026-11-15

Decision: keep the formal environment on GPU PhysX. No source datasets were rewritten or recollected. CPU is faster in these small cases, but an existing successful0.50mm edge episode fails under CPU replay and succeeds in the matched one-environment GPU control. CPU is therefore not certified as a drop-in replacement.

Scope obeys the user's small-test limit:8 recorded-action CPU replays across4 clearances and only4 unique grid positions (`r08_c08`, `r16_c00`, `r13_c01`, `r02_c05`);1 GPU control replay at the failed position; actual ACT/DP model rollouts each use only the same central point `r08_c08`,0.50mm, epoch080 checkpoint. No289-position test or new collection campaign was started.

All4 central CPU replay probes pass. Additional probes:0.10mm/r16_c00,0.25mm/r13_c01 and1.00mm/r02_c05 pass;0.50mm/r16_c00 fails. Total7/8 successful CPU replays. The failed source is an original successful episode, not a recollected replacement. Its CPU TCP trajectory first exceeds0.5mm difference near9.33s (original expert alignment); peg discrepancy exceeds5mm near18.1s (insertion), and the peg is below the table near26.13s (release). The original expert compensated substantial slip in this episode. Replaying its frozen absolute TCP targets under changed numerical dynamics does not recreate that feedback trajectory.

The GPU control repeats the same recorded absolute TCP sequence, one environment, same physical parameters and current evaluation implementation; it succeeds. This supports the CPU/backend difference as a material contributor for this sample, while the probes remain cross-source diagnostics rather than strict same-source replay certificates. The legacy strict `test_replay_dataset.py` check is unchanged. Physics remains480Hz, servo240Hz, policy30Hz and192 position iterations in every probe.

Single-point model diagnostics use CPU physics with GPU1 rendering and GPU1 model inference. Each episode has a60-second simulation timeout:

| Model | Wall time, loop only | Real-time factor | Task result |
|---|---:|---:|---|
| ACT |102.92s|0.583|timeout; lifted, no insertion|
| DP |116.38s|0.516|timeout; lifted, no insertion|

ACT phase totals:environment75.13s,camera22.50s,inference3.33s. DP:environment72.76s,camera25.12s,inference16.29s. These model failures are not a CPU-versus-GPU model comparison: no matched GPU model test of the same point/checkpoint was run. Do not attribute them to CPU alone or describe speed as usable success throughput.

Replay timing:CPU successful probes take roughly28–36s for approximately19–22s simulation. Failed0.50mm edge CPU replay takes44.78s for28.72s simulation; the GPU control takes473.44s. GPU0 also runs the existing queued evaluations, and GPU1 continues training. These are observed concurrent-workload times, not an isolated10x backend speedup guarantee. Initial model initialization onGPU0 hit VRAM pressure; that infrastructure attempt was preserved and retried with rendering onGPU1.

`tools/check_backend_replay.py` is a read-only single-episode cross-backend probe. It validates the recording and records original/current source hashes explicitly; it does not bypass or weaken the strict replay tool. `evaluate_policy.py` now optionally accepts `--policy_device` and `--render_device` separately from physics `--device`, saves phase timing, and limits `cpu_backend_probe` scope to1–4 positions. Defaults preserve existing formal GPU evaluation. Tests now isolate their temporary GPU lock from live evaluation;7 rollout tests pass.

Detailed report: `outputs/reports/cpu_backend_compatibility_20261115.json`. All raw logs, failed infrastructure attempts, NPZ traces, queues and per-case reports: `temp/backend_compatibility_20261115_001/`. Original success labels and file sizes/mtimes were verified unchanged for all8 selected episodes. No default backend, physics precision, controller, success threshold, training configuration or formal rollout queue was switched to CPU.
