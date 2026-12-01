"""Run the pinned upstream HIL-SERL trainer with the YAM experiment."""

import argparse
import json
from pathlib import Path
import sys
from types import ModuleType

import gymnasium as gym

from hil_yam_env import YamInsertion


class ActorLog(gym.Wrapper):
    def __init__(self, env, stream, *, evaluation):
        super().__init__(env)
        self.stream = stream
        self.evaluation = evaluation
        self.episode = 0

    def reset(self, **kwargs):
        self.episode += 1
        self.tick = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        row = dict(info, episode=self.episode, step=self.tick, reward=reward,
                   terminated=terminated, truncated=truncated)
        for key in ('executed_action', 'cartesian_action', 'intervene_action'):
            if key in row:
                row[key] = row[key].tolist()
        self.stream.write(json.dumps(row) + '\n')
        self.tick += 1
        if terminated or truncated:
            self.stream.flush()
        # At this upstream revision the evaluation loop exits only on terminated.
        return obs, reward, terminated or (self.evaluation and truncated), truncated, info


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--hil-repo', type=Path, required=True)
    parser.add_argument('--hil-device', default='cuda:0')
    parser.add_argument('--hil-headless', action='store_true')
    parser.add_argument('--hil-no-intervention', action='store_true')
    parser.add_argument('--hil-max-steps', type=int)
    parser.add_argument('--hil-batch-size', type=int, help='Total batch size, split evenly between online and demo replay')
    parser.add_argument('--hil-output', type=Path, default=Path('outputs/hil_yam_actor'))
    args, trainer_args = parser.parse_known_args()
    if args.hil_max_steps is not None and args.hil_max_steps < 1:
        parser.error('--hil-max-steps must be positive')
    if args.hil_batch_size is not None and (args.hil_batch_size < 2 or args.hil_batch_size % 2):
        parser.error('--hil-batch-size must be a positive even number')
    examples = args.hil_repo.resolve() / 'examples'
    if not (examples / 'train_rlpd.py').is_file():
        parser.error('Pass a local checkout of rail-berkeley/hil-serl')
    sys.path.insert(0, str(examples))
    sys.argv[1:] = [*trainer_args, '--exp_name=yam_insertion']

    from experiments.config import DefaultTrainingConfig

    resources = []

    class YamTrainingConfig(DefaultTrainingConfig):
        setup_mode = 'single-arm-fixed-gripper'
        image_keys = ['wrist']
        replay_buffer_capacity = 20000
        buffer_period = 1000
        checkpoint_period = 5000
        max_steps = args.hil_max_steps or DefaultTrainingConfig.max_steps
        batch_size = args.hil_batch_size or DefaultTrainingConfig.batch_size
        training_starts = 2 * DefaultTrainingConfig.training_starts

        def get_environment(self, fake_env=False, save_video=False, classifier=False):
            if fake_env:
                return YamInsertion(fake=True)
            if save_video:
                raise ValueError('The YAM experiment does not implement upstream --save_video')
            evaluation = bool(train_rlpd.FLAGS.eval_checkpoint_step)
            intervention = not (args.hil_no_intervention or evaluation or args.hil_headless)
            args.hil_output.mkdir(parents=True, exist_ok=True)
            stream = (args.hil_output / 'actions.jsonl').open('x', encoding='utf-8')
            resources.append(stream.close)
            env = YamInsertion(device=args.hil_device, headless=args.hil_headless, intervention=intervention,
                               diagnostics=args.hil_output / 'reset_diagnostics')
            resources.append(env.close)
            return ActorLog(env, stream, evaluation=evaluation)

    # Supply only this experiment registry so simulator actors need no Franka hardware dependencies.
    mappings = ModuleType('experiments.mappings')
    mappings.CONFIG_MAPPING = {'yam_insertion': YamTrainingConfig}
    sys.modules[mappings.__name__] = mappings
    import train_rlpd
    from serl_launcher.data.data_store import MemoryEfficientReplayBuffer, MemoryEfficientReplayBufferDataStore

    class IndependentTransitionStore(MemoryEfficientReplayBufferDataStore):
        def insert(self, transition):
            # Intervention samples and timeouts can interrupt image continuity.
            # Store both images without changing the terminal flag or bootstrap mask.
            with self._lock:
                self._first = True
                MemoryEfficientReplayBuffer.insert(self, transition)

    train_rlpd.MemoryEfficientReplayBufferDataStore = IndependentTransitionStore

    try:
        train_rlpd.app.run(train_rlpd.main)
    finally:
        for close in resources:
            close()


if __name__ == '__main__':
    main()
