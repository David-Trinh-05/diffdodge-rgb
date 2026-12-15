"""Generate the shared DiffDodge world manifests, Gazebo worlds, and sim tensors."""

import argparse
import hashlib
import heapq
import json
import math
from pathlib import Path

import numpy as np


BOUNDS = (0.0, 32.0, -6.0, 6.0, 0.0, 4.0)
START = (1.0, 0.0, 1.5)
GOAL = (26.0, 0.0, 1.5)
SEEDS = {
    "train": range(100000, 200000),
    "dev": range(200000, 200100),
    "test": range(300000, 300100),
    "ood": range(400000, 400050),
    "test2": range(500000, 500100),  # second sealed test, created after the first test was unsealed
    "test3": range(700000, 700100),  # v3 sealed test (docs/PROTOCOL_test3.md), created after LOCK_test3
    "test4": range(900000, 900100),  # v10 sealed test (docs/PROTOCOL_test4.md), generated after PROTOCOL_test4 is frozen
}
FAMILIES = ("normal", "thin", "ood")
DENSITIES = {"sparse": 0.08, "medium": 0.15, "dense": 0.25}
TRAIN_SEEDS = {
    ("normal", "sparse"): range(100000, 110000),
    ("normal", "medium"): range(110000, 120000),
    ("thin", "medium"): range(120000, 130000),
    ("thin", "sparse"): range(130000, 140000),
    ("ood", "sparse"): range(140000, 150000),
    ("ood", "medium"): range(150000, 160000),
    ("ood", "dense"): range(160000, 170000),
}
LAYOUTS = ("one-pillar", "calib-board", "thin-test")


def _round_numbers(value):
    if isinstance(value, (list, tuple)):
        return [_round_numbers(item) for item in value]
    if isinstance(value, dict):
        return {key: _round_numbers(item) for key, item in value.items()}
    if isinstance(value, float):
        return round(value, 4) or 0.0
    return value


def canonical_json(world: dict) -> str:
    return json.dumps(_round_numbers(world), sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_world(world: dict) -> str:
    return hashlib.sha256(canonical_json(world).encode("utf-8")).hexdigest()


def _center(obstacle):
    if obstacle["type"] == "cyl":
        return (*obstacle["xy"], obstacle["h"] / 2)
    return obstacle["c"]


def _footprint_distance(obstacle, x, y):
    """Nonnegative distance to the horizontal projection of a solid obstacle."""
    cx, cy, _ = _center(obstacle)
    dx, dy = x - cx, y - cy
    if obstacle["type"] == "box":
        c, s = math.cos(obstacle["yaw"]), math.sin(obstacle["yaw"])
        hx, hy, _ = np.asarray(obstacle["size"]) / 2
        return np.hypot(np.maximum(abs(c * dx + s * dy) - hx, 0),
                        np.maximum(abs(-s * dx + c * dy) - hy, 0))
    return np.maximum(np.hypot(dx, dy) - obstacle["r"], 0)


def _height_interval(obstacle):
    z = _center(obstacle)[2]
    if obstacle["type"] == "cyl":
        half_height = obstacle["h"] / 2
    elif obstacle["type"] == "box":
        half_height = obstacle["size"][2] / 2
    else:
        half_height = obstacle["r"]
    return z - half_height, z + half_height


def corridor_path(world, step=0.2, radius=0.35):
    """Find a fixed-altitude, four-connected A* path. Return XYZ waypoints or []."""
    xmin, xmax, ymin, ymax, zmin, zmax = world["bounds"]
    sx, sy, z = world["start"]
    gx, gy, gz = world["goal"]
    if gz != z or not zmin + radius <= z <= zmax - radius:
        return []
    # Anchor the lattice at the start so the endpoints stay on the grid.
    ix = np.arange(math.ceil((xmin + radius - sx) / step),
                   math.floor((xmax - radius - sx) / step) + 1)
    iy = np.arange(math.ceil((ymin + radius - sy) / step),
                   math.floor((ymax - radius - sy) / step) + 1)
    xs, ys = sx + ix * step, sy + iy * step
    start = (-int(ix[0]), -int(iy[0]))
    goal = (round((gx - sx) / step) + start[0], round((gy - sy) / step) + start[1])
    for i, j in (start, goal):
        if not (0 <= i < len(xs) and 0 <= j < len(ys)):
            return []
    if not np.allclose((xs[goal[0]], ys[goal[1]]), (gx, gy), rtol=0, atol=1e-8):
        return []

    blocked = np.zeros((len(xs), len(ys)), dtype=bool)
    # Half a grid step of padding covers points between adjacent vertices.
    for obstacle in world["obstacles"]:
        low, high = _height_interval(obstacle)
        if low - radius <= z <= high + radius:
            blocked |= _footprint_distance(obstacle, xs[:, None], ys) <= radius + step / 2
    if blocked[start] or blocked[goal]:
        return []

    queue = [(0, 0, start)]
    steps = {start: 0}
    previous = {}
    while queue:
        _, neg_cost, cell = heapq.heappop(queue)
        if -neg_cost != steps[cell]:
            continue
        if cell == goal:
            path = [(gx, gy, z)]
            while cell != start:
                cell = previous[cell]
                path.append((float(xs[cell[0]]), float(ys[cell[1]]), z))
            return path[::-1]
        i, j = cell
        cost = steps[cell] + 1
        for ni, nj in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
            neighbor = (ni, nj)
            if (0 <= ni < len(xs) and 0 <= nj < len(ys) and not blocked[neighbor]
                    and cost < steps.get(neighbor, math.inf)):
                steps[neighbor] = cost
                previous[neighbor] = cell
                estimate = abs(ni - goal[0]) + abs(nj - goal[1])
                heapq.heappush(queue, (cost + estimate, -cost, neighbor))
    return []


def _world(seed, split, family, density, world_id):
    return dict(schema="dd-world-v1", world_id=world_id, split=split, seed=seed,
                family=family, density=density, bounds=list(BOUNDS), start=list(START),
                goal=list(GOAL), obstacles=[])


def _sample_obstacle(rng, family, thin):
    x, y = float(rng.uniform(START[0], GOAL[0])), float(rng.uniform(-5, 5))
    mat = int(rng.integers(8))
    shape = rng.random()
    if thin or shape < 0.55:
        radius = rng.uniform(0.05, 0.10) if thin else rng.uniform(0.12, 0.40)
        return dict(type="cyl", xy=[x, y], r=float(radius), h=4.0, mat=mat)
    if family == "ood" and shape >= 0.80:
        radius = float(rng.uniform(0.30, 0.70))
        return dict(type="sph", c=[x, y, float(rng.uniform(0.8, 2.8))], r=radius, mat=mat)
    sx, sy = rng.uniform(0.4, 1.4, size=2)
    height = float(rng.uniform(1.8, 4.0))
    return dict(type="box", c=[x, y, height / 2], size=[float(sx), float(sy), height],
                yaw=float(rng.uniform(-math.pi, math.pi)), mat=mat)


def generate(seed: int, split: str, family: str, density: str) -> dict:
    if split not in SEEDS or family not in FAMILIES or density not in DENSITIES:
        raise ValueError("Unknown split, family, or density")
    if density == "dense" and family != "ood":
        raise ValueError("Dense worlds require the ood family")
    seed = int(seed)
    if split == "train":
        seed_range = TRAIN_SEEDS[family, density]
        if seed not in seed_range:
            raise ValueError(f"Train {family}/{density} requires seeds {seed_range.start}–{seed_range.stop - 1}")
        world_id = f"train_{family}_{density}_{seed - seed_range.start:04d}"
    else:
        world_id = f"{split}_{seed - SEEDS[split].start:04d}" if seed in SEEDS[split] else f"{split}_{seed}"
    rng = np.random.default_rng(seed)
    world = _world(seed, split, family, density, world_id)
    # Density is measured across the 25 m flight leg and the 10 m sampling belt.
    count = math.floor((GOAL[0] - START[0]) * 10 * DENSITIES[density] + 0.5)
    thin_count = math.ceil(count * {"normal": 0.0, "thin": 0.4, "ood": 0.5}[family])
    for _ in range(128):
        obstacles = []
        while len(obstacles) < count:
            obstacle = _round_numbers(_sample_obstacle(rng, family, len(obstacles) < thin_count))
            if all(_footprint_distance(obstacle, x, y) >= 1.5 for x, y, _ in (START, GOAL)):
                obstacles.append(obstacle)
        world["obstacles"] = obstacles
        if corridor_path(world):
            return world
        rng = np.random.default_rng(int(rng.integers(0, 2**63)))
    raise RuntimeError(f"No feasible corridor found for seed {seed}")


def to_tensor(worlds: list[dict], nmax: int = 64):
    import torch

    rows = np.zeros((len(worlds), nmax, 8), dtype=np.float32)
    for i, world in enumerate(worlds):
        if len(world["obstacles"]) > nmax:
            raise ValueError(f"{world['world_id']} exceeds the {nmax}-obstacle tensor capacity")
        for j, obstacle in enumerate(world["obstacles"]):
            x, y, z = _center(obstacle)
            kind = obstacle["type"]
            if kind == "cyl":
                rows[i, j] = (1, x, y, z, obstacle["r"], z, 0, 0)
            elif kind == "box":
                sx, sy, sz = np.asarray(obstacle["size"]) / 2
                rows[i, j] = (2, x, y, z, sx, sy, sz, obstacle["yaw"])
            elif kind == "sph":
                rows[i, j] = (3, x, y, z, obstacle["r"], 0, 0, 0)
            else:
                raise ValueError(f"Unknown obstacle type: {kind}")
    return torch.from_numpy(rows)


_COLORS = (
    "0.76 0.18 0.12", "0.18 0.52 0.72", "0.92 0.65 0.17",
    "0.26 0.63 0.29", "0.54 0.26 0.63", "0.12 0.65 0.58",
    "0.76 0.76 0.76", "0.28 0.28 0.28",
)
_SYSTEMS = {
    "Physics": "physics", "UserCommands": "user-commands", "SceneBroadcaster": "scene-broadcaster",
    "Contact": "contact", "Imu": "imu", "AirPressure": "air-pressure",
    "Magnetometer": "magnetometer", "NavSat": "navsat", "Sensors": "sensors",
}


def _static_model(name, pose, shape, color):
    geometry = f"<geometry>{shape}</geometry>"
    return f"""    <model name="{name}">
      <static>true</static>
      <pose>{pose}</pose>
      <link name="link">
        <collision name="collision">{geometry}</collision>
        <visual name="visual">
          {geometry}
          <material><ambient>{color} 1</ambient><diffuse>{color} 1</diffuse></material>
        </visual>
      </link>
    </model>"""


def to_sdf(world: dict) -> str:
    content = ['''<?xml version="1.0"?>
<sdf version="1.9">
  <world name="dd">
    <physics name="px4" type="ode">
      <max_step_size>0.004</max_step_size>
      <real_time_factor>1.0</real_time_factor>
      <real_time_update_rate>250</real_time_update_rate>
    </physics>''']
    for name, filename in _SYSTEMS.items():
        plugin = f'<plugin name="gz::sim::systems::{name}" filename="gz-sim-{filename}-system"'
        body = "><render_engine>ogre2</render_engine></plugin>" if name == "Sensors" else "/>"
        content.append(f"    {plugin}{body}")
    content.append('''    <gravity>0 0 -9.8</gravity>
    <magnetic_field>6e-06 2.3e-05 -4.2e-05</magnetic_field>
    <atmosphere type="adiabatic"/>
    <spherical_coordinates>
      <surface_model>EARTH_WGS84</surface_model>
      <world_frame_orientation>ENU</world_frame_orientation>
      <latitude_deg>47.397971057728974</latitude_deg>
      <longitude_deg>8.546163739800146</longitude_deg>
      <elevation>0</elevation>
      <heading_deg>0</heading_deg>
    </spherical_coordinates>
    <scene><ambient>0.4 0.4 0.4 1</ambient><background>0.7 0.7 0.7 1</background></scene>
    <light name="sun" type="directional">
      <cast_shadows>true</cast_shadows>
      <direction>0.001 0.625 -0.78</direction>
      <diffuse>0.904 0.904 0.904 1</diffuse>
      <specular>0.271 0.271 0.271 1</specular>
    </light>''')
    content.append(_static_model("ground_plane", "16 0 0 0 0 0",
                                 "<plane><normal>0 0 1</normal><size>100 100</size></plane>",
                                 "0.55 0.55 0.55"))
    for i, obstacle in enumerate(world["obstacles"]):
        x, y, z = _center(obstacle)
        yaw = obstacle.get("yaw", 0)
        kind = obstacle["type"]
        if kind == "cyl":
            shape = f"<cylinder><radius>{obstacle['r']}</radius><length>{obstacle['h']}</length></cylinder>"
        elif kind == "box":
            sx, sy, sz = obstacle["size"]
            shape = f"<box><size>{sx} {sy} {sz}</size></box>"
        elif kind == "sph":
            shape = f"<sphere><radius>{obstacle['r']}</radius></sphere>"
        else:
            raise ValueError(f"Unknown obstacle type: {kind}")
        content.append(_static_model(f"obstacle_{i}", f"{x} {y} {z} 0 0 {yaw}",
                                     shape, _COLORS[obstacle["mat"]]))
    content.append("  </world>\n</sdf>\n")
    return "\n".join(content)


def _layout(name, seed):
    world = _world(seed, "calib", "thin" if name == "thin-test" else "normal", "sparse", name)
    if name == "one-pillar":
        world["obstacles"] = [dict(type="cyl", xy=[8.0, 0.0], r=0.15, h=4.0, mat=2)]
    elif name == "calib-board":
        # The board's front face is x=3.10; the camera at start is x=1.10.
        world["obstacles"] = [dict(type="box", c=[3.125, 0.35, 1.65],
                                   size=[0.05, 2.0, 2.0], yaw=0.0, mat=6)]
    else:
        world["obstacles"] = [dict(type="cyl", xy=[x, y], r=0.05, h=4.0, mat=mat)
                              for x, y, mat in ((4.1, -0.35, 0), (9.1, 0.55, 1))]
    return world


def _signature(world):
    cells = set()
    for obstacle in world["obstacles"]:
        x, y, _ = _center(obstacle)
        cells.add((round(x / 0.5), round(y / 0.5)))
    return cells


def _too_similar(left, right):
    return 2 * len(left & right) > len(left | right) or not (left or right)


def _world_files(directory):
    for file in sorted(Path(directory).glob("*/*.json")):
        world = json.loads(file.read_text(encoding="utf-8"))
        if world.get("schema") == "dd-world-v1":
            yield world


def check_overlap(directory):
    """List pairs of world IDs from different splits with Jaccard above 0.5."""
    seen = []
    violations = []
    for world in _world_files(directory):
        if world["split"] == "calib":
            continue
        signature = _signature(world)
        for previous, other_signature in seen:
            if world["split"] != previous["split"] and _too_similar(signature, other_signature):
                violations.append((previous["world_id"], world["world_id"]))
        seen.append((world, signature))
    return violations


def _write_world(directory, world):
    target = directory / world["split"] / world["world_id"]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.with_suffix(".json").write_text(canonical_json(world), encoding="utf-8")
    target.with_suffix(".sdf").write_text(to_sdf(world), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SEEDS)
    parser.add_argument("--n", type=int, default=1)
    parser.add_argument("--family", choices=FAMILIES)
    parser.add_argument("--density", choices=DENSITIES)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--layout", choices=LAYOUTS)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.layout:
        worlds = [_layout(args.layout, args.seed if args.seed is not None else 0)]
    else:
        split = args.split or "dev"
        family = args.family or ("ood" if split == "ood" else "normal")
        density = args.density or "medium"
        if density == "dense" and family != "ood":
            parser.error("dense worlds require the ood family")
        seed_range = TRAIN_SEEDS[family, density] if split == "train" else SEEDS[split]
        first = args.seed if args.seed is not None else seed_range.start
        if first not in seed_range or not 0 < args.n <= seed_range.stop - first:
            parser.error("--seed and --n must select seeds within the split's range")
        existing = [_signature(world) for world in _world_files(args.out)
                    if world["split"] not in (split, "calib")]
        worlds = []
        for seed in range(first, seed_range.stop):
            world = generate(seed, split, family, density)
            signature = _signature(world)
            if any(_too_similar(signature, other) for other in existing):
                continue
            worlds.append(world)
            if len(worlds) == args.n:
                break
        if len(worlds) < args.n:
            parser.error("not enough non-overlapping seeds remain in the split")
    for world in worlds:
        _write_world(args.out, world)
    manifest = {world["world_id"]: sha256_world(world) for world in _world_files(args.out)}
    (args.out / "manifest.lock").write_text(canonical_json(manifest) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
