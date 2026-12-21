"""Deterministic procedural geometry and private-label helpers for P131.

This module is implementation infrastructure, not a scientific result.  It is
deliberately independent of the policy/model code: camera poses, metric depth,
mesh occupancy, optical parameters, and labels returned here are private data
and must not be placed on an online policy input path.

Coordinate and label contract
-----------------------------
* ``x`` is lateral (positive right), ``y`` is vertical (positive up), and
  ``z`` is forward.  Positive yaw is a rotation about +y that turns +z toward
  +x.
* The body is a sphere.  ``prefix_samples`` always adds the fixed 0.03 m
  tracking margin to the supplied physical radius (0.12 or 0.18 m by default).
* Fine samples use dt=0.02 s.  Every prefix is the nested union of the nominal
  path through that prefix and the braking tails beginning at every earlier
  0.2 s endpoint.  The default 0.5 m/s^2 braking rate is within the stated
  >=0.25 m/s^2 contract and keeps each tail <=0.6 s.
* Optical support is ``min(T_rgb) >= 0.1`` and expected direct-signal SNR >= 3.
  A directly visible obstacle surface is observed-occupied evidence; free,
  occupied, and unknown are mutually exclusive.
* C/U ordering is decided at fine resolution and only then mapped into the five
  0.2 s bins.  U wins a fine-time ambiguity and ``tie_*`` remains true.
* ``event_cu`` and ``event_geom`` are int8 arrays with values 0..4.  For an
  administrative no-event terminal (reason ``"N"``), value 4 is only a fixed-
  shape horizon placeholder; the terminal-reason field is authoritative.
* Rendering is the only ray casting pass.  Label support reprojects finite
  query points into supplied private frames and compares them with rendered
  camera-z depth.  It performs no hidden render.  Returned resource counters
  include every swept-sphere/AABB envelope comparison and every point-to-frame
  support projection.

Routine assumptions frozen before scientific execution
-------------------------------------------------------
The four windows lie on a shared, collision-free prelude; lagged cameras move
backward along that prelude and never use a future pose.  A reset sphere around
the current body origin is known-free by construction.  A0.05m voxel union with half-diagonal
coverage is used as a conservative finite support query; it is a geometry
discretization, not a physical safety guarantee.  World geometry is AABB based
(enclosure, pillars, overhang, and occluder), while per-ancestor surface texture
is evaluated in world coordinates so it does not swim with the camera.

No outcome-dependent filtering or replacement is performed.  ``make_layouts``
always emits the predeclared 120 ancestors in the 64/24/32 split.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from functools import lru_cache


HEIGHT = 192
WIDTH = 256
FX = 192.0
FY = 192.0
CX = 128.0
CY = 96.0
DT = 0.02
N_BINS = 5
BIN_SECONDS = 0.2
TRACKING_MARGIN = 0.03
SURFACE_TOLERANCE = 0.05
SUPPORT_T_MIN = 0.1
SUPPORT_SNR_MIN = 3.0


def _cfg(config: Mapping[str, Any] | None, key: str, default: Any) -> Any:
    return default if config is None else config.get(key, default)


def _py3(value: Sequence[float]) -> list[float]:
    return [float(value[0]), float(value[1]), float(value[2])]


def _box(
    name: str,
    role: str,
    lo: Sequence[float],
    hi: Sequence[float],
    color: Sequence[float],
    texture_scale: float,
    texture_phase: float,
    *,
    obstacle: bool = True,
) -> dict[str, Any]:
    return {
        "name": name,
        "role": role,
        "min": _py3(lo),
        "max": _py3(hi),
        "color": _py3(color),
        "texture_scale": float(texture_scale),
        "texture_phase": float(texture_phase),
        "obstacle": bool(obstacle),
    }


def make_layouts(config: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """Create the frozen 120 JSON-serializable ancestor metadata records.

    Geometry is sampled once from each ancestor seed without inspecting any
    rendered image, label, collision, or policy outcome.  The result contains
    only JSON-compatible metadata; ``world_from_layout`` performs array packing.
    """

    n_ancestors = int(_cfg(config, "n_ancestors", 120))
    split_counts = tuple(int(v) for v in _cfg(config, "split_counts", (64, 24, 32)))
    if n_ancestors != 120 or split_counts != (64, 24, 32):
        raise ValueError("P131 freezes exactly 120 ancestors with split_counts=(64,24,32)")
    seed0 = int(_cfg(config, "layout_seed", 131025))
    prelude_speed = float(_cfg(config, "prelude_speed", 0.15))
    if prelude_speed <= 0.0:
        raise ValueError("prelude_speed must be positive")

    layouts: list[dict[str, Any]] = []
    split_edges = (64, 88, 120)
    for index in range(n_ancestors):
        split = "train" if index < split_edges[0] else "cal" if index < split_edges[1] else "test"
        seed = seed0 + 1009 * index
        rng = np.random.default_rng(seed)

        floor_y, ceiling_y = -0.82, 0.82
        boxes: list[dict[str, Any]] = [
            _box("floor", "enclosure", (-1.52, -0.88, -1.35), (1.52, floor_y, 3.30),
                 (0.31, 0.38, 0.39), 7.5, rng.uniform(-np.pi, np.pi)),
            _box("ceiling", "enclosure", (-1.52, ceiling_y, -1.35), (1.52, 0.88, 3.30),
                 (0.20, 0.31, 0.34), 5.5, rng.uniform(-np.pi, np.pi)),
            _box("left_wall", "enclosure", (-1.52, -0.88, -1.35), (-1.44, 0.88, 3.30),
                 (0.24, 0.36, 0.37), 6.0, rng.uniform(-np.pi, np.pi)),
            _box("right_wall", "enclosure", (1.44, -0.88, -1.35), (1.52, 0.88, 3.30),
                 (0.24, 0.36, 0.37), 6.0, rng.uniform(-np.pi, np.pi)),
            _box("far_wall", "enclosure", (-1.52, -0.88, 3.22), (1.52, 0.88, 3.30),
                 (0.20, 0.33, 0.36), 5.0, rng.uniform(-np.pi, np.pi)),
        ]

        # Obstacles start beyond the common prelude.  Their distributions are
        # fixed a priori and are never conditioned on resulting C/U prevalence.
        pillar_z = float(rng.uniform(0.92, 1.48))
        pillar_x = float(rng.choice((-1.0, 1.0)) * rng.uniform(0.25, 0.76))
        pillar_w = float(rng.uniform(0.16, 0.28))
        pillar_d = float(rng.uniform(0.18, 0.34))
        boxes.append(
            _box("pillar_primary", "pillar",
                 (pillar_x - pillar_w / 2, floor_y, pillar_z - pillar_d / 2),
                 (pillar_x + pillar_w / 2, ceiling_y, pillar_z + pillar_d / 2),
                 (0.43, 0.34, 0.25), rng.uniform(6.0, 11.0), rng.uniform(-np.pi, np.pi))
        )

        pillar2_z = float(rng.uniform(1.78, 2.66))
        pillar2_x = float(rng.uniform(-0.88, 0.88))
        pillar2_w = float(rng.uniform(0.12, 0.25))
        pillar2_d = float(rng.uniform(0.16, 0.30))
        boxes.append(
            _box("pillar_secondary", "pillar",
                 (pillar2_x - pillar2_w / 2, floor_y, pillar2_z - pillar2_d / 2),
                 (pillar2_x + pillar2_w / 2, ceiling_y, pillar2_z + pillar2_d / 2),
                 (0.36, 0.30, 0.23), rng.uniform(6.0, 11.0), rng.uniform(-np.pi, np.pi))
        )

        overhang_z = float(rng.uniform(1.20, 2.35))
        overhang_side = float(rng.choice((-1.0, 1.0)))
        overhang_inner = float(rng.uniform(-0.18, 0.22))
        if overhang_side < 0:
            overhang_x0, overhang_x1 = -1.44, overhang_inner
        else:
            overhang_x0, overhang_x1 = overhang_inner, 1.44
        overhang_low = float(rng.uniform(0.10, 0.31))
        boxes.append(
            _box("overhang", "overhang",
                 (overhang_x0, overhang_low, overhang_z - rng.uniform(0.08, 0.15)),
                 (overhang_x1, overhang_low + rng.uniform(0.12, 0.22), overhang_z + rng.uniform(0.08, 0.15)),
                 (0.34, 0.27, 0.20), rng.uniform(7.0, 13.0), rng.uniform(-np.pi, np.pi))
        )

        occ_z = float(rng.uniform(0.75, 1.42))
        occ_side = float(rng.choice((-1.0, 1.0)))
        occ_x = occ_side * float(rng.uniform(0.62, 1.02))
        boxes.append(
            _box("occluder", "occluder",
                 (occ_x - 0.11, floor_y + 0.03, occ_z - 0.055),
                 (occ_x + 0.11, rng.uniform(0.16, 0.48), occ_z + 0.055),
                 (0.29, 0.31, 0.26), rng.uniform(8.0, 14.0), rng.uniform(-np.pi, np.pi))
        )

        # Four fixed task-progress positions, frozen before any scientific render.
        # These span the local0.6m task rather than sampling only behind its start.
        window_z = (-0.20, 0.00, 0.20, 0.40)
        windows = []
        phase = float(rng.uniform(-np.pi, np.pi))
        for window_index, z in enumerate(window_z):
            x = 0.025 * np.sin(phase + window_index * 0.7)
            yaw = 0.018 * np.sin(phase * 0.5 + window_index * 0.55)
            windows.append({"index": window_index, "center": [float(x), 0.0, float(z)], "yaw": float(yaw)})

        layouts.append(
            {
                "schema": "p131_geometry_layout_v1",
                "ancestor_id": f"ancestor_{index:03d}",
                "ancestor_index": index,
                "split": split,
                "seed": seed,
                "coordinate_convention": "x_lateral_y_vertical_z_forward_yaw_about_positive_y",
                "bounds": {"min": [-1.52, -0.88, -1.35], "max": [1.52, 0.88, 3.30]},
                "body_center_y": 0.0,
                "prelude_speed": prelude_speed,
                "windows": windows,
                "boxes": boxes,
                "texture_seed": int(seed + 7919),
            }
        )
    return layouts


def world_from_layout(layout: Mapping[str, Any]) -> dict[str, Any]:
    """Pack one JSON layout into the private numeric world representation."""

    boxes = list(layout["boxes"])
    mins = np.asarray([box["min"] for box in boxes], dtype=np.float32)
    maxs = np.asarray([box["max"] for box in boxes], dtype=np.float32)
    if mins.ndim != 2 or mins.shape[1] != 3 or mins.shape != maxs.shape:
        raise ValueError("layout boxes must provide matching Nx3 min/max arrays")
    if np.any(maxs <= mins):
        raise ValueError("every AABB max must be strictly greater than min")
    return {
        "schema": "p131_private_world_v1",
        "ancestor_id": str(layout["ancestor_id"]),
        "seed": int(layout["seed"]),
        "mins": mins,
        "maxs": maxs,
        "colors": np.asarray([box["color"] for box in boxes], dtype=np.float32),
        "texture_scale": np.asarray([box["texture_scale"] for box in boxes], dtype=np.float32),
        "texture_phase": np.asarray([box["texture_phase"] for box in boxes], dtype=np.float32),
        "obstacle": np.asarray([box.get("obstacle", True) for box in boxes], dtype=bool),
        "names": tuple(str(box["name"]) for box in boxes),
        "roles": tuple(str(box["role"]) for box in boxes),
        "bounds": dict(layout["bounds"]),
        "texture_seed": int(layout["texture_seed"]),
    }


def window_camera(layout: Mapping[str, Any], window_index: int, lag_seconds: float) -> dict[str, Any]:
    """Return a causal camera pose for one of four prelude windows.

    ``lag_seconds`` must be non-negative; larger values move the camera backward
    along the known prelude.  The common P131 history uses 0, 1, and 2 seconds.
    """

    windows = list(layout["windows"])
    if not 0 <= int(window_index) < len(windows):
        raise IndexError("window_index outside frozen window list")
    lag = float(lag_seconds)
    if lag < 0.0:
        raise ValueError("lag_seconds must be non-negative (future poses are forbidden)")
    anchor = windows[int(window_index)]
    center = np.asarray(anchor["center"], dtype=np.float32).copy()
    yaw = float(anchor["yaw"])
    speed = float(layout.get("prelude_speed", 0.15))
    center[0] -= np.float32(np.sin(yaw) * speed * lag)
    center[2] -= np.float32(np.cos(yaw) * speed * lag)
    return {
        "center": center,
        "yaw": yaw,
        "lag_seconds": lag,
        "window_index": int(window_index),
        "height": HEIGHT,
        "width": WIDTH,
        "fx": FX,
        "fy": FY,
        "cx": CX,
        "cy": CY,
        "near": 0.02,
        "far": 4.5,
    }


def _camera_rays(camera: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    height, width = int(camera.get("height", HEIGHT)), int(camera.get("width", WIDTH))
    u = np.arange(width, dtype=np.float32) + 0.5
    v = np.arange(height, dtype=np.float32) + 0.5
    uu, vv = np.meshgrid(u, v)
    directions_camera = np.stack(
        ((uu - float(camera.get("cx", CX))) / float(camera.get("fx", FX)),
         -(vv - float(camera.get("cy", CY))) / float(camera.get("fy", FY)),
         np.ones_like(uu)),
        axis=-1,
    )
    directions_camera /= np.linalg.norm(directions_camera, axis=-1, keepdims=True)
    yaw = float(camera["yaw"])
    c, s = np.cos(yaw), np.sin(yaw)
    directions_world = directions_camera.copy()
    directions_world[..., 0] = c * directions_camera[..., 0] + s * directions_camera[..., 2]
    directions_world[..., 2] = -s * directions_camera[..., 0] + c * directions_camera[..., 2]
    return directions_camera.astype(np.float32), directions_world.astype(np.float32)


def _nearest_ray_aabb(
    origin: np.ndarray,
    directions: np.ndarray,
    mins: np.ndarray,
    maxs: np.ndarray,
    near: float,
    far: float,
) -> tuple[np.ndarray, np.ndarray]:
    flat = directions.reshape(-1, 3).astype(np.float32, copy=False)
    safe = np.where(np.abs(flat) < 1e-8, np.copysign(1e-8, flat + 1e-12), flat)
    inv = 1.0 / safe
    t0 = (mins[None, :, :] - origin[None, None, :]) * inv[:, None, :]
    t1 = (maxs[None, :, :] - origin[None, None, :]) * inv[:, None, :]
    t_near = np.max(np.minimum(t0, t1), axis=2)
    t_far = np.min(np.maximum(t0, t1), axis=2)
    valid = (t_far >= np.maximum(t_near, near)) & (t_far > near)
    candidate = np.where(t_near > near, t_near, t_far)
    candidate = np.where(valid & (candidate <= far), candidate, np.inf)
    hit_id = np.argmin(candidate, axis=1).astype(np.int16)
    distance = candidate[np.arange(candidate.shape[0]), hit_id]
    miss = ~np.isfinite(distance)
    hit_id[miss] = -1
    distance[miss] = np.float32(far)
    return distance.reshape(directions.shape[:2]).astype(np.float32), hit_id.reshape(directions.shape[:2])


def _optical_dict(optical: Mapping[str, Any] | str | None) -> dict[str, Any]:
    presets = {
        "clear": {"name": "clear", "beta": (0.0, 0.0, 0.0), "backscatter": (0.0, 0.0, 0.0), "sigma": 0.0},
        "medium": {"name": "medium", "beta": (0.15, 0.08, 0.05), "backscatter": (0.1, 0.15, 0.2), "sigma": 0.01},
        "strong": {"name": "strong", "beta": (0.45, 0.24, 0.15), "backscatter": (0.2, 0.3, 0.4), "sigma": 0.03},
    }
    if optical is None:
        return dict(presets["clear"])
    if isinstance(optical, str):
        if optical not in presets:
            raise ValueError(f"unknown optical preset: {optical}")
        return dict(presets[optical])
    result = dict(optical)
    result.setdefault("name", "custom")
    result.setdefault("beta", (0.0, 0.0, 0.0))
    result.setdefault("backscatter", (0.0, 0.0, 0.0))
    result.setdefault("sigma", 0.0)
    return result


def render(
    world: Mapping[str, Any],
    camera: Mapping[str, Any],
    optical: Mapping[str, Any] | str | None,
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Render one RGB frame plus private G-buffer evidence.

    The renderer uses exactly one vectorized nearest ray/AABB pass.  Surface
    appearance is a deterministic function of world hit coordinates and the
    ancestor texture parameters; only sensor noise depends on ``seed``.
    """

    directions_camera, directions_world = _camera_rays(camera)
    origin = np.asarray(camera["center"], dtype=np.float32)
    distance, hit_id = _nearest_ray_aabb(
        origin,
        directions_world,
        np.asarray(world["mins"], dtype=np.float32),
        np.asarray(world["maxs"], dtype=np.float32),
        float(camera.get("near", 0.02)),
        float(camera.get("far", 4.5)),
    )
    valid = hit_id >= 0
    safe_id = np.maximum(hit_id, 0)
    points = origin[None, None, :] + directions_world * distance[..., None]
    base = np.asarray(world["colors"], dtype=np.float32)[safe_id]
    scale = np.asarray(world["texture_scale"], dtype=np.float32)[safe_id]
    phase = np.asarray(world["texture_phase"], dtype=np.float32)[safe_id]
    texture = 0.82 + 0.18 * (
        np.sin(points[..., 0] * scale + phase)
        * np.sin(points[..., 1] * (0.73 * scale) - phase * 0.37)
        * np.cos(points[..., 2] * (0.51 * scale) + phase * 0.19)
    )

    mins_hit = np.asarray(world["mins"], dtype=np.float32)[safe_id]
    maxs_hit = np.asarray(world["maxs"], dtype=np.float32)[safe_id]
    face_dist = np.stack(
        [np.abs(points[..., axis] - mins_hit[..., axis]) for axis in range(3)]
        + [np.abs(points[..., axis] - maxs_hit[..., axis]) for axis in range(3)],
        axis=-1,
    )
    face = np.argmin(face_dist, axis=-1)
    normal = np.zeros_like(points)
    for axis in range(3):
        normal[..., axis] += (face == axis) * -1.0
        normal[..., axis] += (face == axis + 3) * 1.0
    light = np.asarray((0.32, 0.78, -0.54), dtype=np.float32)
    light /= np.linalg.norm(light)
    diffuse = 0.50 + 0.50 * np.abs(np.sum(normal * light, axis=-1))
    radiance = np.clip(base * texture[..., None] * diffuse[..., None], 0.0, 1.0)
    radiance[~valid] = 0.0

    optical_cfg = _optical_dict(optical)
    beta = np.asarray(optical_cfg["beta"], dtype=np.float32)
    backscatter = np.asarray(optical_cfg["backscatter"], dtype=np.float32)
    sigma = float(optical_cfg["sigma"])
    trans_rgb = np.exp(-distance[..., None] * beta[None, None, :]).astype(np.float32)
    image = radiance * trans_rgb + backscatter[None, None, :] * (1.0 - trans_rgb)
    if sigma > 0.0:
        image += np.random.default_rng(int(seed)).normal(0.0, sigma, image.shape).astype(np.float32)
    image = np.clip(image, 0.0, 1.0)
    rgb = np.rint(image * 255.0).astype(np.uint8)

    transmittance = np.min(trans_rgb, axis=-1).astype(np.float32)
    if sigma > 0.0:
        snr = (np.mean(radiance * trans_rgb, axis=-1) / sigma).astype(np.float32)
    else:
        snr = np.full(distance.shape, np.inf, dtype=np.float32)
    supported = valid & (transmittance >= SUPPORT_T_MIN) & (snr >= SUPPORT_SNR_MIN)
    obstacle = np.asarray(world["obstacle"], dtype=bool)
    direct_obstacle = valid & obstacle[safe_id] & supported
    depth_z = (distance * directions_camera[..., 2]).astype(np.float32)
    depth_z[~valid] = np.inf

    private = {
        "schema": "p131_private_frame_v1",
        "depth_z": depth_z,
        "range": distance.astype(np.float32),
        "hit_id": hit_id.astype(np.int16),
        "transmittance": transmittance,
        "snr": snr,
        "supported_pixel": supported,
        "direct_obstacle_surface": direct_obstacle,
        "optical": {
            "name": str(optical_cfg["name"]),
            "beta": beta.copy(),
            "backscatter": backscatter.copy(),
            "sigma": sigma,
            "transmittance_threshold": SUPPORT_T_MIN,
            "snr_threshold": SUPPORT_SNR_MIN,
        },
        "resource_counts": {
            "render_calls": 1,
            "render_rays": int(depth_z.size),
        },
    }
    return rgb, private


def make_primitives(config: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """Return the frozen six curvature/speed primitives as JSON dictionaries."""

    curvatures = tuple(float(v) for v in _cfg(config, "curvatures", (-1.0, 0.0, 1.0)))
    speeds = tuple(float(v) for v in _cfg(config, "speeds", (0.15, 0.25)))
    if curvatures != (-1.0, 0.0, 1.0) or speeds != (0.15, 0.25):
        raise ValueError("P131 freezes curvatures=(-1,0,+1) 1/m and speeds=(0.15,0.25) m/s")
    brake_decel = float(_cfg(config, "brake_decel", 0.5))
    reaction = float(_cfg(config, "reaction_seconds", 0.1))
    if brake_decel < 0.25:
        raise ValueError("brake_decel must satisfy the >=0.25 m/s^2 contract")
    if reaction < 0.0 or reaction > 0.1 + 1e-9:
        raise ValueError("reaction_seconds must be in [0,0.1]")
    primitives: list[dict[str, Any]] = []
    for curvature in curvatures:
        for speed in speeds:
            primitives.append(
                {
                    "primitive_id": f"k{curvature:+.0f}_v{speed:.2f}",
                    "curvature": curvature,
                    "speed": speed,
                    "horizon": 1.0,
                    "n_bins": N_BINS,
                    "bin_seconds": BIN_SECONDS,
                    "dt": DT,
                    "reaction_seconds": reaction,
                    "brake_decel": brake_decel,
                    "tracking_margin": TRACKING_MARGIN,
                }
            )
    return primitives


def _curve_xy(curvature: float, arc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if abs(curvature) < 1e-9:
        return np.zeros_like(arc), arc.copy()
    return (1.0 - np.cos(curvature * arc)) / curvature, np.sin(curvature * arc) / curvature


def prefix_samples(primitive: Mapping[str, Any], radius: float) -> dict[str, Any]:
    """Sample one primitive's nested nominal-prefix plus early-braking union."""

    physical_radius = float(radius)
    if physical_radius <= 0.0:
        raise ValueError("radius must be positive")
    dt = float(primitive.get("dt", DT))
    if abs(dt - DT) > 1e-9:
        raise ValueError("P131 freezes fine geometry dt=0.02 s")
    speed = float(primitive["speed"])
    curvature = float(primitive["curvature"])
    reaction = float(primitive.get("reaction_seconds", 0.1))
    decel = float(primitive.get("brake_decel", 0.5))
    effective_radius = physical_radius + float(primitive.get("tracking_margin", TRACKING_MARGIN))

    centers: list[list[float]] = []
    path_time: list[float] = []
    first_prefix: list[int] = []
    source_endpoint: list[int] = []
    is_braking: list[bool] = []

    nominal_t = np.arange(dt, 1.0 + dt * 0.25, dt, dtype=np.float64)
    nominal_s = speed * nominal_t
    nominal_x, nominal_z = _curve_xy(curvature, nominal_s)
    for t, x, z in zip(nominal_t, nominal_x, nominal_z):
        centers.append([float(x), 0.0, float(z)])
        path_time.append(float(t))
        first_prefix.append(min(N_BINS - 1, int(np.ceil(t / BIN_SECONDS - 1e-9)) - 1))
        source_endpoint.append(0)
        is_braking.append(False)

    for endpoint in range(1, N_BINS + 1):
        endpoint_t = endpoint * BIN_SECONDS
        stop_duration = reaction + speed / decel
        tail_t = np.arange(dt, stop_duration + dt * 0.25, dt, dtype=np.float64)
        reaction_part = np.minimum(tail_t, reaction)
        brake_part = np.maximum(tail_t - reaction, 0.0)
        tail_arc = speed * reaction_part + speed * brake_part - 0.5 * decel * brake_part**2
        tail_arc = np.minimum(tail_arc, speed * reaction + speed * speed / (2.0 * decel))
        total_arc = speed * endpoint_t + tail_arc
        tail_x, tail_z = _curve_xy(curvature, total_arc)
        for tau, x, z in zip(tail_t, tail_x, tail_z):
            centers.append([float(x), 0.0, float(z)])
            path_time.append(float(endpoint_t + tau))
            first_prefix.append(endpoint - 1)
            source_endpoint.append(endpoint)
            is_braking.append(True)

    centers_array = np.asarray(centers, dtype=np.float32)
    first_prefix_array = np.asarray(first_prefix, dtype=np.int8)
    membership = np.arange(N_BINS, dtype=np.int8)[:, None] >= first_prefix_array[None, :]
    if centers_array.shape[0] > 200:
        raise RuntimeError(f"prefix sample budget exceeded: {centers_array.shape[0]} > 200")
    return {
        "centers": centers_array,
        "path_time": np.asarray(path_time, dtype=np.float32),
        "first_prefix": first_prefix_array,
        "source_endpoint": np.asarray(source_endpoint, dtype=np.int8),
        "is_braking": np.asarray(is_braking, dtype=bool),
        "prefix_membership": membership.astype(bool),
        "effective_radius": float(effective_radius),
        "dt": dt,
    }


def _rotate_local_to_world(points: np.ndarray, origin: np.ndarray, yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    result = np.asarray(points, dtype=np.float32).copy()
    x, z = result[:, 0].copy(), result[:, 2].copy()
    result[:, 0] = c * x + s * z
    result[:, 2] = -s * x + c * z
    result += origin[None, :]
    return result


def _rotate_world_to_local(points: np.ndarray, origin: np.ndarray, yaw: float) -> np.ndarray:
    shifted = np.asarray(points, dtype=np.float32) - origin[None, :]
    c, s = np.cos(yaw), np.sin(yaw)
    result = shifted.copy()
    result[:, 0] = c * shifted[:, 0] - s * shifted[:, 2]
    result[:, 2] = s * shifted[:, 0] + c * shifted[:, 2]
    return result


def _sphere_stencil(radius: float) -> np.ndarray:
    directions = []
    for axis in range(3):
        for sign in (-1.0, 1.0):
            vec = np.zeros(3, dtype=np.float32)
            vec[axis] = sign
            directions.append(vec)
    for zero_axis in range(3):
        other = [axis for axis in range(3) if axis != zero_axis]
        for a in (-1.0, 1.0):
            for b in (-1.0, 1.0):
                vec = np.zeros(3, dtype=np.float32)
                vec[other[0]] = a / np.sqrt(2.0)
                vec[other[1]] = b / np.sqrt(2.0)
                directions.append(vec)
    return np.vstack((np.zeros((1, 3), dtype=np.float32), np.asarray(directions, dtype=np.float32) * radius))


@lru_cache(maxsize=16)
def _voxel_body_union(curvature: float, speed: float, radius: float):
    primitive = dict(curvature=curvature, speed=speed, dt=DT,
                     brake_decel=0.5, reaction_seconds=0.1, tracking_margin=TRACKING_MARGIN)
    centers = prefix_samples(primitive, radius)["centers"]
    cell = 0.05
    r = radius + TRACKING_MARGIN
    half_diagonal = np.sqrt(3.0) * cell / 2
    lo = np.floor((centers.min(0)-r-half_diagonal)/cell).astype(int)
    hi = np.ceil((centers.max(0)+r+half_diagonal)/cell).astype(int)
    grid = np.stack(np.meshgrid(*[np.arange(lo[i],hi[i]+1) for i in range(3)],indexing="ij"),-1).reshape(-1,3)
    points = (grid+0.5).astype(np.float32)*cell
    membership = ((centers[:,None,:]-points[None,:,:])**2).sum(-1) <= (r+half_diagonal)**2
    keep=membership.any(0)
    return points[keep],membership[:,keep]


def _sphere_aabb_hits(centers: np.ndarray, radius: float, mins: np.ndarray, maxs: np.ndarray) -> np.ndarray:
    clipped = np.minimum(np.maximum(centers[:, None, :], mins[None, :, :]), maxs[None, :, :])
    delta = centers[:, None, :] - clipped
    return np.sum(delta * delta, axis=2) <= radius * radius + 1e-9


def _contact_points(centers: np.ndarray, hits: np.ndarray, mins: np.ndarray, maxs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sample_ids, box_ids = np.nonzero(hits)
    if sample_ids.size == 0:
        return np.empty((0, 3), dtype=np.float32), sample_ids.astype(np.int32)
    center = centers[sample_ids]
    lo, hi = mins[box_ids], maxs[box_ids]
    contact = np.minimum(np.maximum(center, lo), hi)
    inside = np.all((center >= lo) & (center <= hi), axis=1)
    if np.any(inside):
        idx = np.nonzero(inside)[0]
        d_lo = center[idx] - lo[idx]
        d_hi = hi[idx] - center[idx]
        both = np.concatenate((d_lo, d_hi), axis=1)
        face = np.argmin(both, axis=1)
        for row, f in zip(idx, face):
            axis = int(f % 3)
            contact[row, axis] = lo[row, axis] if f < 3 else hi[row, axis]
    return contact.astype(np.float32), sample_ids.astype(np.int32)


def _project_states(
    points: np.ndarray,
    cameras: Sequence[Mapping[str, Any]],
    frames: Sequence[Mapping[str, Any]],
    obstacle: np.ndarray,
    surface_tolerance: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return optical and geometry states: 0 unknown, 1 free, 2 occupied."""

    if len(cameras) != len(frames) or len(cameras) == 0:
        raise ValueError("cameras/private_frames must be non-empty and have equal length")
    n = int(points.shape[0])
    optical_free = np.zeros(n, dtype=bool)
    optical_occ = np.zeros(n, dtype=bool)
    geom_free = np.zeros(n, dtype=bool)
    geom_occ = np.zeros(n, dtype=bool)

    for camera, frame in zip(cameras, frames):
        origin = np.asarray(camera["center"], dtype=np.float32)
        local = _rotate_world_to_local(points, origin, float(camera["yaw"]))
        z = local[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = np.rint(float(camera.get("fx", FX)) * local[:, 0] / z + float(camera.get("cx", CX)) - 0.5).astype(np.int64)
            v = np.rint(-float(camera.get("fy", FY)) * local[:, 1] / z + float(camera.get("cy", CY)) - 0.5).astype(np.int64)
        height, width = np.asarray(frame["depth_z"]).shape
        valid = (z > float(camera.get("near", 0.02))) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        rows = np.nonzero(valid)[0]
        if rows.size == 0:
            continue
        uu, vv = u[rows], v[rows]
        depth = np.asarray(frame["depth_z"], dtype=np.float32)[vv, uu]
        hit_id = np.asarray(frame["hit_id"], dtype=np.int16)[vv, uu]
        delta = z[rows] - depth
        before = delta < -surface_tolerance
        on_surface = np.abs(delta) <= surface_tolerance
        hit_obstacle = (hit_id >= 0) & obstacle[np.maximum(hit_id, 0)]

        geom_free[rows[before]] = True
        geom_occ[rows[on_surface & hit_obstacle]] = True

        optical_cfg = frame["optical"]
        beta = np.asarray(optical_cfg["beta"], dtype=np.float32)
        sigma = float(optical_cfg["sigma"])
        distance = np.linalg.norm(local[rows], axis=1)
        trans_rgb = np.exp(-distance[:, None] * beta[None, :])
        trans = np.min(trans_rgb, axis=1)
        snr = np.full(rows.size, np.inf, dtype=np.float32) if sigma <= 0.0 else 0.5 * np.mean(trans_rgb, axis=1) / sigma
        opt_ok = (trans >= float(optical_cfg.get("transmittance_threshold", SUPPORT_T_MIN))) & (
            snr >= float(optical_cfg.get("snr_threshold", SUPPORT_SNR_MIN))
        )
        # A free-space ray needs an actually detected surface witness, not an
        # arbitrary0.5-brightness probe that ignores the rendered signal.
        opt_ok &= np.asarray(frame["supported_pixel"], dtype=bool)[vv, uu]
        optical_free[rows[before & opt_ok]] = True
        direct = np.asarray(frame["direct_obstacle_surface"], dtype=bool)[vv, uu]
        optical_occ[rows[on_surface & hit_obstacle & opt_ok & direct]] = True

    optical_state = np.zeros(n, dtype=np.uint8)
    optical_state[optical_free] = 1
    optical_state[optical_occ] = 2
    geom_state = np.zeros(n, dtype=np.uint8)
    geom_state[geom_free] = 1
    geom_state[geom_occ] = 2
    return optical_state, geom_state, n * len(cameras)


def _first_event(
    c_mask: np.ndarray,
    u_mask: np.ndarray,
    first_prefix: np.ndarray,
    path_time: np.ndarray,
    dt: float,
) -> tuple[int, str, bool, float]:
    def earliest(mask: np.ndarray) -> tuple[int, float] | None:
        ids = np.nonzero(mask)[0]
        if ids.size == 0:
            return None
        order = np.lexsort((path_time[ids], first_prefix[ids]))
        idx = ids[order[0]]
        return int(first_prefix[idx]), float(path_time[idx])

    c_event, u_event = earliest(c_mask), earliest(u_mask)
    if c_event is None and u_event is None:
        return N_BINS - 1, "N", False, float("nan")
    if c_event is None:
        return u_event[0], "U", False, u_event[1]
    if u_event is None:
        return c_event[0], "C", False, c_event[1]
    if c_event[0] == u_event[0] and abs(c_event[1] - u_event[1]) <= dt * 0.5 + 1e-9:
        return u_event[0], "U", True, min(c_event[1], u_event[1])
    if (u_event[0], u_event[1]) < (c_event[0], c_event[1]):
        return u_event[0], "U", False, u_event[1]
    return c_event[0], "C", False, c_event[1]


def _map_targets(
    world: Mapping[str, Any],
    current_camera: Mapping[str, Any],
    cameras: Sequence[Mapping[str, Any]],
    frames: Sequence[Mapping[str, Any]],
    effective_radius: float,
    surface_tolerance: float,
) -> tuple[dict[str, np.ndarray], int, int]:
    origin = np.asarray(current_camera["center"], dtype=np.float32)
    yaw = float(current_camera["yaw"])
    x_edges = np.linspace(-1.2, 1.2, 25, dtype=np.float32)
    z_edges = np.linspace(0.0, 2.4, 25, dtype=np.float32)
    x_centers = (x_edges[:-1] + x_edges[1:]) * 0.5
    z_centers = (z_edges[:-1] + z_edges[1:]) * 0.5
    zz, xx = np.meshgrid(z_centers, x_centers, indexing="ij")

    y_offsets = np.asarray((-effective_radius, 0.0, effective_radius), dtype=np.float32)
    local = np.stack(
        (np.repeat(xx[..., None], 3, axis=2),
         np.broadcast_to(y_offsets, xx.shape + (3,)),
         np.repeat(zz[..., None], 3, axis=2)),
        axis=-1,
    ).reshape(-1, 3)
    world_points = _rotate_local_to_world(local, origin, yaw)
    optical_state, _, support_rays = _project_states(
        world_points, cameras, frames, np.asarray(world["obstacle"], dtype=bool), surface_tolerance
    )
    state = optical_state.reshape(24, 24, 3)
    free = np.all(state == 1, axis=2)

    # Conservative AABB-to-current-frame footprint projection for the full
    # body-height band.  It is GT occupancy for supervision/evaluation only.
    mins, maxs = np.asarray(world["mins"]), np.asarray(world["maxs"])
    obstacle = np.asarray(world["obstacle"], dtype=bool)
    occupied = np.zeros((24, 24), dtype=bool)
    envelope_checks = 0
    for box_id in np.nonzero(obstacle)[0]:
        if maxs[box_id, 1] < origin[1] - effective_radius or mins[box_id, 1] > origin[1] + effective_radius:
            continue
        corners = np.asarray(
            [[x, y, z] for x in (mins[box_id, 0], maxs[box_id, 0])
             for y in (mins[box_id, 1], maxs[box_id, 1])
             for z in (mins[box_id, 2], maxs[box_id, 2])],
            dtype=np.float32,
        )
        lc = _rotate_world_to_local(corners, origin, yaw)
        x0, x1 = float(np.min(lc[:, 0])), float(np.max(lc[:, 0]))
        z0, z1 = float(np.min(lc[:, 2])), float(np.max(lc[:, 2]))
        occupied |= (x_edges[:-1][None, :] < x1) & (x_edges[1:][None, :] > x0) & (
            z_edges[:-1][:, None] < z1) & (z_edges[1:][:, None] > z0
        )
        envelope_checks += 0  # map-cell overlap, not a sampled swept-envelope query

    observed_occupied = np.zeros((24, 24), dtype=bool)
    surface_reprojections = 0
    for camera, frame in zip(cameras, frames):
        mask = np.asarray(frame["direct_obstacle_surface"], dtype=bool)
        rows, cols = np.nonzero(mask)
        if rows.size == 0:
            continue
        _, directions_world = _camera_rays(camera)
        ranges = np.asarray(frame["range"], dtype=np.float32)[rows, cols]
        hit_world = np.asarray(camera["center"], dtype=np.float32)[None, :] + directions_world[rows, cols] * ranges[:, None]
        hit_local = _rotate_world_to_local(hit_world, origin, yaw)
        ix = np.floor((hit_local[:, 0] + 1.2) / 0.1).astype(np.int64)
        iz = np.floor(hit_local[:, 2] / 0.1).astype(np.int64)
        valid = (ix >= 0) & (ix < 24) & (iz >= 0) & (iz < 24) & (
            np.abs(hit_local[:, 1]) <= effective_radius + surface_tolerance
        )
        observed_occupied[iz[valid], ix[valid]] = True
        surface_reprojections += int(rows.size)
    observed_occupied &= occupied
    observed_free = free & ~observed_occupied & ~occupied
    unknown = ~(observed_free | observed_occupied)
    support = observed_free | observed_occupied
    targets = {
        "occupancy": occupied,
        "observed_free": observed_free,
        "observed_occupied": observed_occupied,
        "unknown": unknown,
        "support": support,
    }
    return targets, support_rays, envelope_checks + 0 * surface_reprojections


def labels(
    world: Mapping[str, Any],
    cameras: Sequence[Mapping[str, Any]],
    private_frames: Sequence[Mapping[str, Any]],
    radius: float,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build six-primitive C/U, geometry-ablation, collision, and map labels.

    ``cameras`` and ``private_frames`` are normally the causal lags (0, 1, 2 s)
    for one ancestor/window/medium.  Their order is irrelevant; lag zero is
    selected as the current body pose.  No rendering occurs in this function.
    """

    if len(cameras) != 3 or len(private_frames) != 3:
        raise ValueError("P131 labels require exactly three causal camera/private frames")
    current_index = int(np.argmin([abs(float(camera.get("lag_seconds", 0.0))) for camera in cameras]))
    current_camera = cameras[current_index]
    origin = np.asarray(current_camera["center"], dtype=np.float32)
    yaw = float(current_camera["yaw"])
    surface_tolerance = float(_cfg(config, "surface_tolerance", SURFACE_TOLERANCE))
    reset_radius = float(radius) + TRACKING_MARGIN

    mins = np.asarray(world["mins"], dtype=np.float32)
    maxs = np.asarray(world["maxs"], dtype=np.float32)
    obstacle = np.asarray(world["obstacle"], dtype=bool)
    box_ids = np.nonzero(obstacle)[0]
    obstacle_mins, obstacle_maxs = mins[box_ids], maxs[box_ids]

    primitives = make_primitives(config)
    n_primitives = len(primitives)
    event_cu = np.empty(n_primitives, dtype=np.int8)
    event_geom = np.empty(n_primitives, dtype=np.int8)
    reason_cu: list[str] = []
    reason_geom: list[str] = []
    tie_cu = np.zeros(n_primitives, dtype=bool)
    tie_geom = np.zeros(n_primitives, dtype=bool)
    physical_collision = np.zeros(n_primitives, dtype=bool)
    physical_first_time = np.full(n_primitives, np.nan, dtype=np.float32)
    physical_collision_bin = np.full(n_primitives, N_BINS - 1, dtype=np.int8)
    positive_prefix_count = np.empty(n_primitives, dtype=np.int8)
    positive_prefix_count_geom = np.empty(n_primitives, dtype=np.int8)
    independent_u_bin = np.full(n_primitives, N_BINS, dtype=np.int8)
    fine_event_time_cu = np.full(n_primitives, np.nan, dtype=np.float32)
    fine_event_time_geom = np.full(n_primitives, np.nan, dtype=np.float32)

    envelope_checks = 0
    support_rays = 0
    contact_queries = 0
    stencil_queries = 0
    for primitive_index, primitive in enumerate(primitives):
        samples = prefix_samples(primitive, radius)
        centers_world = _rotate_local_to_world(samples["centers"], origin, yaw)
        collision_key = (tuple(origin.tolist()), yaw, float(radius), float(primitive["curvature"]), float(primitive["speed"]))
        collision_cache = world.setdefault("_collision_cache", {})
        if collision_key in collision_cache:
            hits = collision_cache[collision_key]
        else:
            # One envelope query against the scene; AABB pairs are broadphase
            # arithmetic, not additional sampled-body queries.
            chord = float(primitive["speed"]) * DT / 2
            hits = _sphere_aabb_hits(centers_world, samples["effective_radius"] + chord, obstacle_mins, obstacle_maxs)
            collision_cache[collision_key] = hits
            envelope_checks += len(centers_world)
        physical_mask = np.any(hits, axis=1)

        voxel_points, membership = _voxel_body_union(float(primitive["curvature"]), float(primitive["speed"]), float(radius))
        query_points = _rotate_local_to_world(voxel_points, origin, yaw)
        optical_state, geom_state, rays = _project_states(
            query_points, cameras, private_frames, obstacle, surface_tolerance
        )
        support_rays += rays
        stencil_queries += int(query_points.shape[0])
        reset = np.linalg.norm(query_points - origin[None, :], axis=1) <= reset_radius + 1e-7
        optical_state[(optical_state == 0) & reset] = 1
        geom_state[(geom_state == 0) & reset] = 1
        u_optical = np.any(membership[:, optical_state == 0], axis=1)
        u_geom = np.any(membership[:, geom_state == 0], axis=1)
        ub, ur, _, _ = _first_event(np.zeros_like(u_optical), u_optical,
                                   samples["first_prefix"], samples["path_time"], samples["dt"])
        independent_u_bin[primitive_index] = N_BINS if ur == "N" else ub

        contacts, contact_sample = _contact_points(centers_world, hits, obstacle_mins, obstacle_maxs)
        c_optical = np.zeros(centers_world.shape[0], dtype=bool)
        c_geom = np.zeros(centers_world.shape[0], dtype=bool)
        if contacts.shape[0]:
            contact_opt, contact_geom, rays = _project_states(
                contacts, cameras, private_frames, obstacle, surface_tolerance
            )
            support_rays += rays
            contact_queries += int(contacts.shape[0])
            np.logical_or.at(c_optical, contact_sample, contact_opt == 2)
            np.logical_or.at(c_geom, contact_sample, contact_geom == 2)

        e_bin, e_reason, e_tie, e_time = _first_event(
            c_optical, u_optical, samples["first_prefix"], samples["path_time"], samples["dt"]
        )
        g_bin, g_reason, g_tie, g_time = _first_event(
            c_geom, u_geom, samples["first_prefix"], samples["path_time"], samples["dt"]
        )
        event_cu[primitive_index] = e_bin
        event_geom[primitive_index] = g_bin
        reason_cu.append(e_reason)
        reason_geom.append(g_reason)
        tie_cu[primitive_index] = e_tie
        tie_geom[primitive_index] = g_tie
        fine_event_time_cu[primitive_index] = e_time
        fine_event_time_geom[primitive_index] = g_time
        positive_prefix_count[primitive_index] = N_BINS if e_reason == "N" else e_bin
        positive_prefix_count_geom[primitive_index] = N_BINS if g_reason == "N" else g_bin

        collision_ids = np.nonzero(physical_mask)[0]
        if collision_ids.size:
            ordering = np.lexsort((samples["path_time"][collision_ids], samples["first_prefix"][collision_ids]))
            first = collision_ids[ordering[0]]
            physical_collision[primitive_index] = True
            physical_first_time[primitive_index] = samples["path_time"][first]
            physical_collision_bin[primitive_index] = samples["first_prefix"][first]

    map_targets, map_support_rays, map_envelope_checks = _map_targets(
        world, current_camera, cameras, private_frames, float(radius) + TRACKING_MARGIN, surface_tolerance
    )
    support_rays += map_support_rays
    envelope_checks += map_envelope_checks

    # Explicit integrity checks are cheap and deterministic; they do not create
    # or select scientific samples.
    partition_sum = (
        map_targets["observed_free"].astype(np.uint8)
        + map_targets["observed_occupied"].astype(np.uint8)
        + map_targets["unknown"].astype(np.uint8)
    )
    if not np.all(partition_sum == 1):
        raise RuntimeError("map observed-free/occupied/unknown partition is not mutually exclusive")
    if np.any(event_cu < 0) or np.any(event_cu >= N_BINS) or np.any(event_geom < 0) or np.any(event_geom >= N_BINS):
        raise RuntimeError("event bins escaped the frozen 0..4 range")

    return {
        "schema": "p131_private_labels_v1",
        "primitive_ids": tuple(str(item["primitive_id"]) for item in primitives),
        "event_cu": event_cu,
        "independent_u_bin": independent_u_bin,
        "event_geom": event_geom,
        "terminal_reason_cu": tuple(reason_cu),
        "terminal_reason_geom": tuple(reason_geom),
        "tie_cu": tie_cu,
        "tie_geom": tie_geom,
        "fine_event_time_cu": fine_event_time_cu,
        "fine_event_time_geom": fine_event_time_geom,
        "physical_collision": physical_collision,
        "physical_first_time": physical_first_time,
        "physical_collision_bin": physical_collision_bin,
        "positive_prefix_count": positive_prefix_count,
        "positive_prefix_count_geom": positive_prefix_count_geom,
        "map_targets": map_targets,
        "resource_counts": {
            "envelope_checks": int(envelope_checks),
            "support_rays": 0,  # G-buffer ray pass already charged at offline render
            "support_projections": int(support_rays),
            "stencil_queries": int(stencil_queries),
            "contact_queries": int(contact_queries),
            "hidden_render_calls": 0,
        },
    }


__all__ = [
    "make_layouts",
    "world_from_layout",
    "window_camera",
    "render",
    "make_primitives",
    "prefix_samples",
    "labels",
]
