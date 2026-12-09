"""Shared measured task geometry. No simulator, IK or dataset dependency."""
import numpy as np
import env_config as cfg


def geometry_diagnostic_thresholds():
    return dict(radial_m=cfg.RADIAL_GEOMETRY_TOLERANCE_M, bottom_m=cfg.BOTTOM_GEOMETRY_TOLERANCE_M)


def contact_gate_pass(radial, bottom, thresholds=None, *, check_radial=True):
    thresholds = geometry_diagnostic_thresholds() if thresholds is None else thresholds
    return bool(radial is not None and bottom is not None
        and np.isfinite([radial, bottom]).all()
        and (not check_radial or radial <= thresholds['radial_m']) and bottom <= thresholds['bottom_m'])


def peg_geometry(position, axis, hole_top, hole_radius, peg_diameter):
    position, axis, hole_top = map(lambda value: np.asarray(value, dtype=float), (position, axis, hole_top))
    axis = axis / np.linalg.norm(axis)
    if axis[2] < 0:
        axis = -axis
    tip = position - .5 * cfg.PEG_LENGTH_M * axis
    depth = max(0., float(hole_top[2] - tip[2]))
    xy_error = None
    envelope = float(np.linalg.norm(position[:2] - hole_top[:2])) + cfg.PEG_LENGTH_M / 2 + peg_diameter / 2
    inside = False
    if axis[2] > .1:
        entrance = position + axis * ((hole_top[2] - position[2]) / axis[2])
        xy_error = float(np.linalg.norm(entrance[:2] - hole_top[:2]))
        envelope = max(xy_error, float(np.linalg.norm(tip[:2] - hole_top[:2]))) + peg_diameter / (2 * axis[2])
        inside = bool(envelope <= hole_radius and depth > 0
            and tip[2] >= hole_top[2] - cfg.WORKPIECE_HEIGHT_M - cfg.OBJECT_CONTACT_OFFSET_M
            and position[2] + .5 * cfg.PEG_LENGTH_M * axis[2] >= hole_top[2])
    lowest_z = tip[2] - peg_diameter / 2 * np.sqrt(max(0., 1 - axis[2] ** 2))
    return dict(axis=axis, tip=tip, depth=depth, axis_xy_error=xy_error,
        radial_envelope=envelope, geometry_inside=inside,
        tilt_deg=float(np.degrees(np.arccos(np.clip(axis[2], 0., 1.)))), lowest_z=float(lowest_z))


def held_hil_inside(metric, hole_radius, hole_top_z):
    # Allow small contact-solver overlap, while requiring the peg to span the mouth.
    tolerance = 0.00025
    return bool(metric['axis'][2] > .1
        and metric['depth'] > 0
        and metric['radial_envelope'] <= hole_radius + tolerance
        and metric['lowest_z'] >= hole_top_z - cfg.WORKPIECE_HEIGHT_M - tolerance
        and metric['tip'][2] + cfg.PEG_LENGTH_M * metric['axis'][2] >= hole_top_z)


def tip_inside_hole(metric, hole_top, hole_radius):
    return bool(np.linalg.norm(metric['tip'][:2] - hole_top[:2]) <= hole_radius)


def release_ready(opened, tip_z, peg_speed, geometry_inside, insertion_depth, *, success_depth_m=None):
    table_top = cfg.TABLE_POSITION_M[2] + cfg.TABLE_SIZE_M[2] / 2
    depth_threshold = cfg.INSERTION_SUCCESS_DEPTH_M if success_depth_m is None else success_depth_m
    at_bottom = abs(tip_z - table_top) <= cfg.RELEASE_BOTTOM_TOLERANCE_M
    return bool(opened and geometry_inside and insertion_depth >= depth_threshold
        and (success_depth_m is not None or at_bottom)
        and peg_speed <= cfg.RELEASE_MAX_PEG_SPEED_M_S)
