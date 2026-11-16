"""Shared measured task geometry. No simulator, IK or dataset dependency."""
import numpy as np
import env_config as cfg


def position_settling_rate(history, timestamp, position, window_s):
    """Conservative XYZ position-envelope rate, retaining a full time window."""
    if history and timestamp < history[-1][0]:
        history.clear()
    sample = (float(timestamp), np.asarray(position, dtype=float).copy())
    if history and timestamp == history[-1][0]:
        history[-1] = sample
    else:
        history.append(sample)
    while len(history) > 2 and history[1][0] <= timestamp - window_s:
        history.pop(0)
    span = history[-1][0] - history[0][0]
    if span < window_s - 1e-9:
        return float('inf')
    return float(np.linalg.norm(np.ptp([sample[1] for sample in history], axis=0)) / span)


def geometry_diagnostic_thresholds():
    return dict(radial_m=cfg.RADIAL_GEOMETRY_TOLERANCE_M, bottom_m=cfg.BOTTOM_GEOMETRY_TOLERANCE_M)


def contact_gate_pass(radial, bottom, thresholds=None):
    thresholds = geometry_diagnostic_thresholds() if thresholds is None else thresholds
    return bool(radial is not None and bottom is not None
        and np.isfinite([radial, bottom]).all()
        and radial <= thresholds['radial_m'] and bottom <= thresholds['bottom_m'])


def alignment_limits(hole_radius, peg_diameter):
    """Relaxed entry tolerance, bounded by the actual radial clearance."""
    clearance = float(hole_radius - peg_diameter / 2)
    if clearance <= 0:
        raise ValueError('Alignment requires positive effective radial clearance')
    xy = min(cfg.ALIGN_MAX_AXIS_ERROR_M, clearance * cfg.ALIGN_CLEARANCE_FRACTION)
    tilt = min(cfg.ALIGN_MAX_TILT_DEG,
               float(np.degrees(np.arctan2(clearance - xy, cfg.INSERTION_SUCCESS_DEPTH_M))))
    return dict(xy_m=xy, tilt_deg=tilt, effective_radial_clearance_m=clearance)


def insertion_release_ready(geometry, hole_radius):
    """Depth transition; historical quality overshoot is diagnostic only.

    Final release still checks the peg is inside the hole, at the bottom and
    settled. This transition must not retain a hidden 50um hard gate.
    """
    return bool(np.isfinite(geometry['depth']) and geometry['depth'] >= cfg.INSERTION_SUCCESS_DEPTH_M)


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


def release_ready(opened, tip_z, peg_speed, geometry_inside, insertion_depth):
    table_top = cfg.TABLE_POSITION_M[2] + cfg.TABLE_SIZE_M[2] / 2
    return bool(opened and geometry_inside and insertion_depth >= cfg.INSERTION_SUCCESS_DEPTH_M
        and abs(tip_z - table_top) <= cfg.RELEASE_BOTTOM_TOLERANCE_M
        and peg_speed <= cfg.RELEASE_MAX_PEG_SPEED_M_S)
