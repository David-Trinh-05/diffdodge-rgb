"""Evaluate a DiffDodge policy on a packed sim split and write one JSON per world."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from . import noise, train_bptt
from .baseline import BASELINES
from .da2.infer import file_sha256
from .evaluate import validate_result
from .geometry import obstacle_sdf
from .policy import Actor
from .sim import SimCfg, parse_cam_offset
from .worlds import SEEDS

SYSTEMS = ("bptt_clean", "bptt_gauss", "bptt_bridge", "ppo", "b1", "b2")
SPLITS = ("dev", "test", "test2", "test3", "ood")


def pool_ids(pool, split):
    ids = pool["ids"]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Pool must contain nonempty, unique world IDs")
    seeds = []
    for world_id in ids:
        prefix, _, index = world_id.partition("_")
        if prefix != split or len(index) != 4 or not index.isascii() or not index.isdigit():
            raise ValueError(f"Pool ID {world_id!r} does not match --split {split}")
        seed = SEEDS[split].start + int(index)
        if seed not in SEEDS[split]:
            raise ValueError(f"World ID outside the locked seed range: {world_id}")
        seeds.append(seed)
    obstacles = pool["obstacles"]
    if obstacles.ndim != 3 or obstacles.shape[0] != len(ids) or not obstacles.shape[1] or obstacles.shape[2] != 8:
        raise ValueError("Expected pool['obstacles'] to have shape [worlds, obstacles, 8]")
    for key, shape in (("start", (len(ids), 3)), ("goal", (len(ids), 3))):
        if tuple(pool[key].shape) != shape:
            raise ValueError(f"Expected pool[{key!r}] to have shape {shape}")
    return ids, seeds


def load_policy(path, device):
    checkpoint = path / "best.pt" if path.is_dir() else path
    meta = json.loads(checkpoint.with_name("policy.json").read_text(encoding="utf-8"))
    if meta["schema"] != "dd-policy-v1":
        raise ValueError("Expected policy.json with schema dd-policy-v1")
    sd = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if train_bptt.sha256_state(sd) != meta["sha256"]:
        raise ValueError("best.pt does not match policy.json sha256")
    xy, z = meta["a_max"]
    cfg = SimCfg(**({"cam_offset": 0.10} | (meta.get("sim_cfg") or {})))
    cfg.dr = False
    cfg.render_hw = tuple(meta["render_hw"])
    cfg.ctl_hz = 1 / meta["dt"]
    cfg.a_max_xy, cfg.a_max_z = xy, z
    if train_bptt.pool_of(cfg) != meta["pool"]:
        raise ValueError("Checkpoint render_hw and pool disagree")
    actor = Actor(a_max_xy=xy, a_max_z=z, in_ch=int((meta.get("frame_stack") or {}).get("k", 1)))
    actor.load_state_dict(sd)
    if not torch.equal(actor.a_scale, torch.tensor([xy, xy, z])):
        raise ValueError("Actor command limits do not match policy.json")
    return actor.to(device).eval(), cfg, meta, checkpoint


def training_summary(meta, checkpoint):
    summary = {key: meta[key] for key in ("wall_s", "transitions", "best_dev_rate", "budget_min") if key in meta}
    if summary.get("best_dev_rate") == -1:
        summary.pop("best_dev_rate")
    log = checkpoint.with_name("log.jsonl")
    if log.is_file():
        first_80 = None
        with log.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row.get("u") == 1:
                    first_80 = None
                if first_80 is None and row.get("dev_rate", -1) >= 0.8:
                    first_80 = dict(t80_s=row.get("t"), transitions_to_80=row.get("transitions"))
        summary.update(first_80 or {})
    # BPTT fine-tune (clean_sNf) continues stage 1 (clean_sN): report the whole 90+25 min run, not stage 2 alone.
    # shortcut: stage 1 found by dir name and transitions = updates x batch 64 x horizon 150 (train_bptt defaults,
    # not stored in policy.json); store batch/horizon/transitions in train_bptt if those defaults ever change.
    stage1 = checkpoint.parent.with_name(checkpoint.parent.name[:-1]) / "policy.json"
    if meta.get("init_from") and checkpoint.parent.name.endswith("f") and stage1.is_file():
        meta1 = json.loads(stage1.read_text(encoding="utf-8"))
        wall1 = meta1["wall_s"]
        summary["wall_s"] = round(wall1 + meta["wall_s"], 1)
        summary["budget_min"] = round(summary["wall_s"] / 60)
        summary["transitions"] = (meta1["updates"] + meta["updates"]) * 64 * 150
        if meta1.get("best_dev_rate", -1) < 0.8 and summary.get("t80_s") is not None:
            summary["t80_s"] = round(wall1 + summary["t80_s"], 1)
    return summary


def evaluate_batch(actor, worlds, device, cfg, obs_fn, seed):
    """Collect trace metrics via BPTT's public observation callback and policy callable."""
    positions, clearances, wall, latencies = [], [], [], []
    device = torch.device(device)
    started = time.perf_counter()
    sim = None
    obs_started = started

    def observe(depth, env):
        nonlocal sim, obs_started
        sim = env
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        wall.append(time.perf_counter() - started)
        positions.append(sim.p)
        clearances.append(sim.min_clear)
        obs_started = time.perf_counter()
        return obs_fn(depth, sim) if obs_fn is not None else depth

    def policy(depth, state):
        action = actor(depth, state)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        latencies.append((time.perf_counter() - obs_started) * 1000.0)
        return action

    ev = train_bptt.evaluate(policy, *worlds, device, sim_cfg=cfg, obs_fn=observe, seed=seed)
    wall.append(time.perf_counter() - started)
    positions.append(sim.p)
    clearances.append(sim.min_clear)
    clearances[0] = obstacle_sdf(positions[0], sim.obs) - cfg.r_drone
    positions = torch.stack(positions).cpu().numpy()
    clearances = np.minimum(torch.stack(clearances).cpu().numpy(), positions[..., 2] - 0.1)
    path_steps = np.linalg.norm(np.diff(positions, axis=0), axis=-1)
    for i, (outcome, t_sim) in enumerate(zip(ev["outcomes"], ev["t_end"])):
        steps = round(t_sim * cfg.ctl_hz)
        p50, p95 = np.percentile(latencies[:steps], [50, 95])
        yield dict(outcome=outcome, t_sim=t_sim, t_wall=wall[steps],
                   min_clearance=float(clearances[:steps + 1, i].min()), path_len=float(path_steps[:steps, i].sum()),
                   z_max=float(positions[:steps + 1, i, 2].max()),
                   lat_p50=float(p50), lat_p95=float(p95), hz=dict(img=cfg.ctl_hz, policy=cfg.ctl_hz, pub=0))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy", "--ckpt", dest="policy", required=True, type=Path, help="Directory or best.pt")
    ap.add_argument("--pool", required=True, type=Path)
    ap.add_argument("--split", required=True, choices=SPLITS)
    ap.add_argument("--unseal", action="store_true")
    ap.add_argument("--system", required=True, choices=SYSTEMS)
    ap.add_argument("--train-seed", required=True, type=int)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--noise", choices=("clean", "gauss", "bridge"), default="clean")
    ap.add_argument("--err-dir", default=noise.ERR_DIR, type=Path)
    ap.add_argument("--gauss-sigma", type=float)
    ap.add_argument("--manifest", type=Path, help="manifest.lock, auto-detected beside the pool if present")
    ap.add_argument("--out", required=True, type=Path, help="Results directory")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, help="Evaluate only the first N worlds of the selected pool")
    ap.add_argument("--eval-seed", type=int, default=0)
    ap.add_argument("--cam-offset", type=parse_cam_offset, metavar="X,Y,Z")
    args = ap.parse_args(argv)
    if args.split in ("test", "test2", "test3") and not args.unseal:
        ap.error("--split test is sealed. Pass --unseal only after the evaluation lock.")
    if args.batch < 1 or args.train_seed < 0 or (args.limit is not None and args.limit < 1):
        ap.error("batch and limit must be positive and train-seed must be nonnegative")
    try:
        pool = torch.load(args.pool, map_location="cpu", weights_only=True)
        ids, seeds = pool_ids(pool, args.split)
        ids, seeds = ids[:args.limit], seeds[:args.limit]
        pool_sha = file_sha256(args.pool)
        manifest = args.manifest
        sibling = args.pool.with_name("manifest.lock")
        if manifest is None and sibling.is_file():
            manifest = sibling
        manifest_sha = pool_sha
        if manifest is not None:
            locked = json.loads(manifest.read_text(encoding="utf-8"))
            if missing := set(ids) - locked.keys():
                raise ValueError(f"Pool IDs absent from manifest: {sorted(missing)}")
            manifest_sha = file_sha256(manifest)
        actor, cfg, meta, checkpoint = load_policy(args.policy, args.device)
        if args.cam_offset is not None:
            cfg.cam_offset = args.cam_offset
        if args.system in BASELINES:
            policy_sha, baseline = BASELINES[args.system]
            actor, training = baseline().to(args.device).act, {}
        else:
            training, policy_sha = training_summary(meta, checkpoint), meta["sha256"]
        obs_fn = None
        noise_meta = dict(kind="clean")
        if args.noise != "clean":
            obs_fn = noise.make_obs_fn(args.noise, args.device, sigma_g=args.gauss_sigma, err_dir=str(args.err_dir))
            noise_meta = dict(obs_fn.meta)
            if args.noise == "bridge":
                noise_meta["err_model_sha"] = file_sha256(args.err_dir / "err_model.pt")
                noise_meta["err_json_sha"] = file_sha256(args.err_dir / "err.json")
        config = dict(sim_cfg=asdict(cfg), noise=noise_meta, eval_seed=args.eval_seed, batch=args.batch,
                      goal_radius_m=1.0, goal_hold_s=0.3, time_limit_s=20.0, v_cruise=3.0)
        config_sha = hashlib.sha256(json.dumps(config, sort_keys=True, allow_nan=False).encode()).hexdigest()
        shared = dict(schema="dd-result-v1", environment="sim", git=train_bptt.git_hash(), split=args.split,
                      system=args.system, train_seed=args.train_seed, cmd_mode="acceleration",
                      policy_sha=policy_sha, da2_sha=noise_meta.get("da2_sha"), manifest_sha=manifest_sha,
                      manifest_source="manifest.lock" if manifest is not None else "pool", pool_sha=pool_sha,
                      config_sha=config_sha, config=config, infra_retries=0, training=training)
        args.out.mkdir(parents=True, exist_ok=True)
        for start in range(0, len(ids), args.batch):
            end = min(start + args.batch, len(ids))
            batch = tuple(pool[key][start:end] for key in ("obstacles", "start", "goal"))
            stats = evaluate_batch(actor, batch, args.device, cfg, obs_fn, args.eval_seed)
            for world_id, seed, metrics in zip(ids[start:end], seeds[start:end], stats, strict=True):
                run_id = f"{world_id}__{args.system}__s{args.train_seed}"
                row = validate_result(shared | dict(run_id=run_id, world_id=world_id, world_seed=seed) | metrics)
                (args.out / f"{run_id}.json").write_text(json.dumps(row, indent=2, allow_nan=False) + "\n",
                                                        encoding="utf-8")
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        ap.error(str(error))


if __name__ == "__main__":
    main()
