# Single-expert simulation performance audit (2026-11-15)

This audit uses one Cartesian expert at the grid centre, grid-centre initial posture, the original 480 Hz physics / 240 Hz servo / 30 Hz policy schedule, 192 position iterations, unchanged contacts/friction/PD/gravity compensation, and the original 640x360 RGB-D camera. No production datasets are rewritten. Baseline source is frozen under `temp/simulation_speed_20261115/baseline_source`.

Two training process groups on GPU1 are temporarily frozen in memory to avoid measuring their GPU contention as simulation cost. A separate guard resumes them after an explicit completion marker or a 30-minute timeout. GPU0's existing rollout continues. Timing excludes process startup and eight camera warmup captures. Unprofiled full episodes are the throughput evidence; cProfile runs are short diagnostic samples and are not used to claim speedup.

Initial results: a complete original 0.50 mm expert succeeds after19.24375 simulation seconds,578 policy intervals, taking149.202 wall seconds (real-time factor0.129). Native `SimulationContext.step` accounts for115.547 seconds (~77.4%). This includes native simulate/fetch and synchronization, not an isolated GPU-kernel measurement. Full wrapper stepping takes142.752 seconds; its nested components must not be added to that total. Camera capture takes4.467 seconds (~3.0%), task observations/scoring9.377 seconds (~6.3%), and expert observer4.036 seconds (~2.7%).

Safe final code simplifications in `env_yam.py`:

- Copy the fixed per-environment hole positions to the device once, while retaining independent returned snapshots.
- Combine finite/joint-limit/gripper-limit validation results into one host synchronization. All checks and errors remain.
- Read unchanged joint limits and frozen policy opening once per policy interval, retaining every servo's IK, slew limiting and joint-bound enforcement.

No frequency, solver iteration count, physical material, geometry, camera, controller gains, force budget, expert decision logic or task acceptance threshold is changed by these simplifications. Existing raw datasets and training source signatures are untouched. Producer source fingerprints change as expected; this is not permission to bypass provenance checks or silently mix future recording revisions.

Rejected experiments are retained only under `temp`: full host-observation caching (no measurable total gain, reverted); one PhysX thread (startup problem, rejected); two threads (no substantial gain, restored to8); disabling runtime scene queries after the startup collision check (no substantial gain, not applied); GPU partition count1 (small timing change but trajectories differ, not applied). A separate solver16 diagnostic, if present, changes numerical physics only inside an isolated source copy and is not a production recommendation or accepted compatibility result.

The initial final-code0.50mm comparison succeeds with578 intervals at the same19.24375 simulation seconds, wall149.826 seconds. All578 boundary samples of issued absolute actions, TCP pose, arm joints and peg pose match the baseline bit for bit. There is no demonstrated overall speedup:149.2 versus149.8 seconds is effectively unchanged, not an improvement. A tight0.10mm paired check is also performed; consult the final JSON report for its results.

These are compatibility samples, not exhaustive testing of all1156 positions. Together with the restricted, value-preserving implementation changes, they support continuing to use existing datasets; no recollection is performed or requested. They do not certify different solver or GPU-partition settings.

The current implementation has not achieved real-time simulation. Even removing every Python/camera/observer cost while leaving the measured native-step cost unchanged would still take~115 seconds to advance~19 seconds. Changes to execution settings should therefore be benchmarked, and any change to numerical/contact dynamics must pass compatibility validation before adoption.

Artifacts: `temp/simulation_speed_20261115/` contains each baseline/candidate log, phase timing, trace NPZ, source snapshot and rejected candidate. Final compact results are recorded in `outputs/reports/single_expert_performance_20261115.json`. The reusable measurement tool is `tools/benchmark_single_expert.py`; it writes no dataset episodes. The test output belongs in temp, not production data/output roots.

Final verification:0.10mm baseline159.365s versus final158.846s for19.141667s simulated; both succeed and all575 boundary trace samples are bitwise identical. Together with0.50mm this is1153 identical boundary samples.37 relevant regression tests pass. No meaningful overall speedup is demonstrated in either case.

Isolated attribution results (all short runs include cProfile, so compare only these profiled runs): original GPU192 iterations:3s simulated /21.261s wall, native step15.412s; solver16:3s /9.275s, native3.608s; CPU PhysX with192 iterations:3s /4.856s, native0.731s. Both solver16 and CPU traces differ from the original GPU baseline and neither is adopted. These tests identify numerical solver workload and the small-scene GPU execution path as promising directions, but do not establish that legacy recorded episodes remain replay-compatible under those alternatives. A future cross-backend replay test must retain provenance and must not bypass the existing strict replay source check.

The original training process groups were resumed in memory by the guard after testing; ACT and DP remain training and optimizer steps continue. Physical parameters, backend and all acceptance/safety checks remain unchanged in the adopted program. No runtime scene-query, thread-count or GPU-partition experiment is retained.
