"""Native four-camera row identity check using distinct visual-only colour markers."""
import argparse
import json
from pathlib import Path


def main():
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser(description=__doc__)
    AppLauncher.add_app_launcher_args(parser)
    parser.add_argument('--output_dir', type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error('Choose a fresh output directory')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.enable_cameras = True
    launcher = AppLauncher(args)
    try:
        import numpy as np
        from PIL import Image
        from pxr import Gf, UsdGeom
        import isaaclab.sim as sim_utils
        from env_yam import create_simulation, ParallelYamScene, get_current_stage
        from env_dataset import WristCamera
        sim = create_simulation(args.device)
        scene = ParallelYamScene(sim, 4)
        light = sim_utils.DomeLightCfg(intensity=1500.)
        light.func('/World/Light', light)
        cameras = WristCamera([p + '/YAM/Geometry/world/base' for p in scene.scene.env_prim_paths])
        colours = [(1., 0., 0.), (0., 1., 0.), (0., 0., 1.), (1., 1., 0.)]
        for row, colour in enumerate(colours):
            # USD cameras look down local -Z. Parenting avoids relying on the
            # pose-view mapping that this independent image test must verify.
            path = cameras.camera_paths[row] + '/IdentityMarker'
            marker = UsdGeom.Sphere.Define(get_current_stage(), path)
            marker.CreateRadiusAttr(.025)
            marker.AddTranslateOp().Set(Gf.Vec3d(0., 0., -.15))
            material_path = f'/World/CameraIdentityMaterial{row}'
            material = sim_utils.PreviewSurfaceCfg(diffuse_color=colour, emissive_color=colour)
            material.func(material_path, material)
            sim_utils.bind_visual_material(path, material_path)
        # Fabric captures scene topology at reset; author markers beforehand.
        sim.reset()
        scene.reset()
        for _ in range(8):
            frames = cameras.capture_all(sim, 0.)
        results = []
        for row, frame in enumerate(frames):
            rgb = frame['rgb']
            y, x = np.array(rgb.shape[:2]) // 2
            mean = rgb[y-5:y+5, x-5:x+5].mean(axis=(0, 1))
            active = mean > mean.max() * .6
            expected = np.array(colours[row]) > 0
            depth = float(np.median(frame['depth'][y-5:y+5, x-5:x+5]))
            passed = bool(mean.max() > 50 and np.array_equal(active, expected) and .10 < depth < .15)
            Image.fromarray(rgb).save(args.output_dir / f'row_{row:03d}.png')
            results.append(dict(row=row, passed=passed, centre_rgb=mean.tolist(), centre_depth_m=depth,
                                camera=cameras.metadata(row)))
        get_current_stage().GetRootLayer().Export(str(args.output_dir / 'stage.usda'))
        report = dict(passed=all(r['passed'] for r in results), rows=results,
                      diagnostic_markers_only=True, training_data_collected=False)
        (args.output_dir / 'result.json').write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2), flush=True)
        if not report['passed']:
            raise RuntimeError('Native camera row identity check failed')
    finally:
        from env_yam import close_simulation
        close_simulation(launcher.app)


if __name__ == '__main__':
    main()
