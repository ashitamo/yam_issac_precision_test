"""Post-hoc HIL-SERL run analyzer: Intervention Rate, Cycle Time, State Visitation, and Q/U/Std curves."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


def resolve_action_logs(inputs):
    logs = []
    for raw in inputs:
        p = Path(raw)
        if p.is_file():
            logs.append(p)
        elif p.is_dir():
            actor_dir = p / 'actor' if (p / 'actor').is_dir() else p
            found = sorted(actor_dir.rglob('actions.jsonl'))
            if not found:
                raise FileNotFoundError(f'No actions.jsonl found under {p}')
            logs.extend(found)
        else:
            raise FileNotFoundError(f'Path does not exist: {p}')
    return logs


def load_episodes(logs):
    """Load completed non-reset episodes in chronological order across one or more logs."""
    episodes = []
    for log_path in logs:
        by_ep = {}
        with log_path.open(encoding='utf-8') as fh:
            for line in fh:
                row = json.loads(line)
                ep = by_ep.setdefault(row['episode'], dict(
                    log=str(log_path), local_ep=row['episode'], steps=0, intervened_steps=0,
                    done=False, success=False, reason='', hole_xy=[0., 0.], peg_xy=[0., 0.],
                    q_trace=[], u_trace=[], std_trace=[], tip_xy_trace=[],
                ))
                ep['steps'] += 1
                if row.get('intervened'):
                    ep['intervened_steps'] += 1
                if 'hole_xy_offset_m' in row:
                    ep['hole_xy'] = row['hole_xy_offset_m']
                if 'reset_xy_offset_m' in row:
                    ep['peg_xy'] = row['reset_xy_offset_m']
                if 'live_policy_q' in row:
                    ep['q_trace'].append((ep['steps'], float(row['live_policy_q'])))
                if 'live_policy_u' in row:
                    ep['u_trace'].append((ep['steps'], float(row['live_policy_u'])))
                if 'live_policy_std' in row:
                    ep['std_trace'].append((ep['steps'], float(row['live_policy_std'])))
                if 'tip_offset_mm' in row:
                    ep['tip_xy_trace'].append(row['tip_offset_mm'][:2])
                if row.get('terminated') or row.get('truncated'):
                    ep['done'] = True
                    ep['success'] = bool(row.get('success'))
                    ep['reason'] = row.get('reason', '')
        for _, ep in sorted(by_ep.items()):
            if ep['done'] and ep['reason'] != 'operator_reset':
                ep['intervention_rate'] = ep['intervened_steps'] / max(1, ep['steps'])
                ep['autonomous'] = ep['intervened_steps'] == 0
                episodes.append(ep)
    return episodes


def rolling_mean(values, window=20):
    out = []
    for i in range(len(values)):
        chunk = values[max(0, i - window + 1):i + 1]
        out.append(sum(chunk) / len(chunk))
    return out


def plot_analysis(episodes, output_path, window=20):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    if not episodes:
        raise ValueError('No completed valid episodes found in the provided logs')

    xs = np.arange(1, len(episodes) + 1)
    succ = [100. * int(e['success']) for e in episodes]
    auto_succ = [100. * int(e['success'] and e['autonomous']) for e in episodes]
    intv_rate = [100. * e['intervention_rate'] for e in episodes]
    cycles = [e['steps'] for e in episodes]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=130)
    fig.suptitle(f'HIL-SERL Training Diagnostics ({len(episodes)} valid episodes)', fontsize=14, fontweight='bold')

    # 1. Success Rate & Intervention Rate (Figure 4)
    ax = axes[0, 0]
    ax.plot(xs, rolling_mean(succ, window), label=f'Total Success (roll-{window})', color='#2ca02c', lw=2)
    ax.plot(xs, rolling_mean(auto_succ, window), label=f'Autonomous Success (roll-{window})', color='#1f77b4', lw=2)
    ax.plot(xs, rolling_mean(intv_rate, window), label=f'Intervention Rate (roll-{window})', color='#d62728', lw=2, ls='--')
    ax.set_title('Success Rate & Intervention Rate')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Percentage (%)')
    ax.set_ylim(-5, 105)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best', fontsize=8.5)

    # 2. Cycle Time (Figure 4)
    ax = axes[0, 1]
    for mask, color, label in (
        ([e['success'] and e['autonomous'] for e in episodes], '#1f77b4', 'Auto success'),
        ([e['success'] and not e['autonomous'] for e in episodes], '#ff7f0e', 'Intv success'),
        ([not e['success'] for e in episodes], '#d62728', 'Failed'),
    ):
        idx = [x for x, m in zip(xs, mask) if m]
        val = [c for c, m in zip(cycles, mask) if m]
        if idx:
            ax.scatter(idx, val, s=18, alpha=0.7, color=color, label=label)
    ax.plot(xs, rolling_mean(cycles, window), color='#222222', lw=2, label=f'Cycle Time (roll-{window})')
    ax.set_title('Cycle Time (Steps per Episode)')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Steps (10 Hz = 0.1 s/step)')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best', fontsize=8.5)

    # 3. State Visitation (Figure 6)
    ax = axes[1, 0]
    has_tip_traces = any(e['tip_xy_trace'] for e in episodes)
    if has_tip_traces:
        early_pts = np.array([pt for e in episodes[:max(1, len(episodes) // 4)] for pt in e['tip_xy_trace']])
        late_pts = np.array([pt for e in episodes[-max(1, len(episodes) // 4):] for pt in e['tip_xy_trace']])
        if len(early_pts):
            ax.scatter(early_pts[:, 0], early_pts[:, 1], s=6, alpha=0.25, color='#d62728', label='Early 25% episodes')
        if len(late_pts):
            ax.scatter(late_pts[:, 0], late_pts[:, 1], s=6, alpha=0.35, color='#1f77b4', label='Late 25% episodes')
        circle = plt.Circle((0, 0), 5.0, color='#2ca02c', fill=False, lw=1.5, ls='--', label='Hole mouth (r=5 mm)')
        ax.add_patch(circle)
        ax.set_title('State Visitation: Peg Tip Relative to Hole (mm)')
        ax.set_xlabel('Tip X - Hole X (mm)')
        ax.set_ylabel('Tip Y - Hole Y (mm)')
    else:
        for mask, color, marker, label in (
            ([e['success'] and e['autonomous'] for e in episodes], '#1f77b4', 'o', 'Auto success'),
            ([e['success'] and not e['autonomous'] for e in episodes], '#ff7f0e', '^', 'Intv success'),
            ([not e['success'] for e in episodes], '#d62728', 'x', 'Failed'),
        ):
            pts = [[(e['hole_xy'][0] - e['peg_xy'][0]) * 1000., (e['hole_xy'][1] - e['peg_xy'][1]) * 1000.]
                   for e, m in zip(episodes, mask) if m]
            if pts:
                arr = np.asarray(pts)
                ax.scatter(arr[:, 0], arr[:, 1], s=24, alpha=0.75, color=color, marker=marker, label=label)
        ax.set_title('Workspace Coverage: Initial (Hole - Peg) XY Offset (mm)')
        ax.set_xlabel('dX (mm)')
        ax.set_ylabel('dY (mm)')
    ax.axhline(0, color='gray', lw=0.6)
    ax.axvline(0, color='gray', lw=0.6)
    ax.set_aspect('equal', adjustable='datalim')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best', fontsize=8.5)

    # 4. Single-Episode Q Curve & Critic Uncertainty U (Figure 6)
    ax = axes[1, 1]
    q_eps = [e for e in episodes if len(e['q_trace']) >= 3]
    early_ep = next((e for e in q_eps if e['success']), q_eps[0] if q_eps else None)
    late_auto = next((e for e in reversed(q_eps) if e['success'] and e['autonomous']), q_eps[-1] if q_eps else None)
    if early_ep is not None:
        t, q = zip(*early_ep['q_trace'])
        ax.plot(t, q, color='#ff7f0e', lw=1.8, alpha=0.85,
                label=f'Early Q (ep {episodes.index(early_ep) + 1})')
        if early_ep['u_trace']:
            tu, u = zip(*early_ep['u_trace'])
            ax.plot(tu, u, color='#ff7f0e', lw=1.2, ls=':', alpha=0.8, label='Early U |Q1-Q2|')
    if late_auto is not None and late_auto is not early_ep:
        t, q = zip(*late_auto['q_trace'])
        ax.plot(t, q, color='#1f77b4', lw=2.2,
                label=f'Late Auto Q (ep {episodes.index(late_auto) + 1})')
        if late_auto['u_trace']:
            tu, u = zip(*late_auto['u_trace'])
            ax.plot(tu, u, color='#1f77b4', lw=1.3, ls=':', label='Late Auto U |Q1-Q2|')
        if late_auto['std_trace']:
            ts, s = zip(*late_auto['std_trace'])
            ax.plot(ts, s, color='#2ca02c', lw=1.4, ls='--', label='Late Auto Policy Std')
    ax.set_title('Single-Episode Q-value, Uncertainty U & Policy Std')
    ax.set_xlabel('Step within Episode')
    ax.set_ylabel('Value')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best', fontsize=8.5)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', nargs='+', help='Run directories or actions.jsonl paths (in chronological order)')
    parser.add_argument('--output', type=Path, default=Path('hil_serl_data/analysis/hil_run_diagnostics.png'))
    parser.add_argument('--window', type=int, default=20)
    args = parser.parse_args()
    logs = resolve_action_logs(args.inputs)
    episodes = load_episodes(logs)
    plot_analysis(episodes, args.output, window=args.window)
    last = episodes[-args.window:]
    auto = [e for e in last if e['autonomous']]
    print(f'Saved diagnostics chart to {args.output.resolve()}')
    print(f'Total valid episodes: {len(episodes)} | Last {len(last)}: '
          f'success {sum(e["success"] for e in last)}/{len(last)}, '
          f'auto {sum(e["success"] for e in auto)}/{len(auto)}, '
          f'avg intv {100. * sum(e["intervention_rate"] for e in last) / len(last):.1f}%, '
          f'avg cycle {sum(e["steps"] for e in last) / len(last):.1f} steps')


if __name__ == '__main__':
    main()
