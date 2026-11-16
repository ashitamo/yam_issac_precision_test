"""Compare native IK/gravity inputs at the same pose across full resets."""
import argparse
import json
from pathlib import Path


def main():
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output_dir', type=Path, required=True)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error('Use a new output directory')
    args.output_dir.mkdir(parents=True)
    launcher = AppLauncher(args)
    from env_yam import create_simulation, ParallelYamScene, YamPickInsertEnv, CartesianYamEnv, gravity_compensation, close_simulation
    import numpy as np
    import torch
    try:
        sim = create_simulation(args.device)
        scene = ParallelYamScene(sim, 4, .1)
        sim.reset()
        low = YamPickInsertEnv(scene, .1)
        env = CartesianYamEnv(low)
        arrays = {}
        for attempt in range(2):
            obs, _ = env.reset()
            for _ in range(8):
                sim.render()
            for name, value in dict(q=obs['joint_position'], pose=obs['ee_pose_base'],
                    root=scene.robot.articulation.data.root_state_w,
                    jacobian=scene.robot.get_ee_jacobian_base(),
                    gravity=gravity_compensation(scene.robot.articulation)).items():
                arrays[f'{attempt}_{name}'] = value.cpu().numpy().copy()
            action = torch.cat([obs['joint_position']+.02, obs['gripper_opening']],dim=1)
            for _ in range(40):
                low.step(action)
        differences = {name: float(np.max(np.abs(arrays['0_'+name]-arrays['1_'+name])))
                       for name in ('q','root','pose','jacobian','gravity')}
        np.savez(args.output_dir/'inputs.npz',**arrays)
        (args.output_dir/'result.json').write_text(json.dumps(differences,indent=2))
        print(differences,flush=True)
    finally:
        close_simulation(launcher.app)


if __name__ == '__main__':
    main()
