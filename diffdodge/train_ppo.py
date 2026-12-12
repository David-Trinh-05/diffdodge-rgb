"""Train the shared DiffDodge Actor with clipped PPO (B2, RQ1, K10)."""

import argparse
from copy import copy
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from .depth_proc import depth_proc
from .geometry import obstacle_sdf, split_by_type
from .losses import LossCfg
from .policy import Actor
from .sim import Z_CEIL, DodgeSim, SimCfg
from .train_bptt import evaluate, git_hash, pool_of, random_starts, sha256_state, target_velocity

SUCCESS_BONUS, COLLISION_PENALTY = 10.0, -10.0
GOAL_R, HOLD_S, EPISODE_S = 1.0, 0.3, 20.0


def gae(reward, value, next_value, terminated, truncated, gamma=0.99, lam=0.95):
    """Bootstrap at truncation with the final observation and stop recursion at both boundaries."""
    delta = reward + gamma * next_value * (~terminated) - value
    carry = torch.zeros_like(value[0])
    advantages = torch.empty_like(value)
    continues = ~(terminated | truncated)
    for t in reversed(range(len(reward))):
        carry = delta[t] + gamma * lam * continues[t] * carry
        advantages[t] = carry
    return advantages, advantages + value


USE_GUIDE = False   # set from --guide (same default as BPTT: off, see BOARD D1)


def load_pool(spec, device, default_weight=1.0):
    """Read BPTT's pool specification and its optional matching privileged guide."""
    path, _, weight = spec.partition(":")
    pool = torch.load(path, map_location="cpu", weights_only=True)
    guide = None
    guide_path = Path(path.replace("_pool.pt", "_guide.pt"))
    if USE_GUIDE and guide_path != Path(path) and guide_path.is_file():
        data = torch.load(guide_path, map_location="cpu", weights_only=True)
        if data["ids"] != pool["ids"]:
            raise ValueError(f"Guide IDs do not match {path}")
        guide = data["field"].to(device)
    weight = float(weight) if weight else default_weight
    if not len(pool["obstacles"]) or not math.isfinite(weight) or weight <= 0:
        raise ValueError(f"Expected a nonempty pool and positive finite weight for {path}")
    return dict(obs=pool["obstacles"].to(device), start=pool["start"].to(device),
                goal=pool["goal"].to(device), guide=guide, w=weight)


def draw(pools, n, gen):
    """Sample pools by weight, then draw worlds with replacement as in BPTT."""
    counts = torch.multinomial(torch.tensor([pool["w"] for pool in pools]), n,
                               replacement=True, generator=gen).bincount(minlength=len(pools))
    parts = []
    for pool, count in zip(pools, counts.tolist()):
        if count:
            idx = torch.randint(len(pool["obs"]), (count,), generator=gen).to(pool["obs"].device)
            parts.append(tuple(pool[k][idx] if pool[k] is not None else None
                               for k in ("obs", "start", "goal", "guide")))
    obs, start, goal, guides = zip(*parts)
    guide = None if any(g is None for g in guides) else torch.cat(guides)
    return torch.cat(obs), torch.cat(start), torch.cat(goal), guide


class ActorCritic(nn.Module):
    """Actor (the deployed network) and a critic with its OWN depth CNN + state MLP and a scalar value head.

    D6: the first version shared the actor trunk; with unnormalised returns the value loss (~1e5) dominated the
    shared gradient (clipped to norm 1) and PPO never left 0 % dev success in 115 min. Separate trunks + return-std
    reward scaling is the standard fix (Andrychowicz et al. 2021, "What matters in on-policy RL").
    """

    def __init__(self, cfg):
        super().__init__()
        self.actor = Actor(a_max_xy=cfg.a_max_xy, a_max_z=cfg.a_max_z)
        self.critic = Actor(a_max_xy=cfg.a_max_xy, a_max_z=cfg.a_max_z)   # only cnn + smlp are used
        self.value_head = nn.Sequential(nn.Linear(256, 256), nn.ELU(), nn.Linear(256, 1))
        self.log_std = nn.Parameter(torch.full((3,), math.log(0.5)))

    def features(self, depth, state):
        return torch.cat([self.actor.cnn(depth), self.actor.smlp(state)], -1)

    def value(self, depth, state):
        h = torch.cat([self.critic.cnn(depth), self.critic.smlp(state)], -1)
        return self.value_head(h).squeeze(-1)

    def forward(self, depth, state):
        mean = torch.tanh(self.actor.head(self.features(depth, state)))
        return torch.distributions.Normal(mean, self.log_std.exp()), self.value(depth, state)


class RunningStd:
    """Running variance of the discounted return, used to scale rewards (no mean shift)."""

    def __init__(self, device):
        self.n, self.mean, self.m2 = 0, torch.zeros((), device=device, dtype=torch.float64), torch.zeros((), device=device, dtype=torch.float64)

    def update(self, x):
        x = x.double().flatten()
        n, mean, var = x.numel(), x.mean(), x.var(unbiased=False)
        tot = self.n + n
        delta = mean - self.mean
        self.mean = self.mean + delta * n / tot
        self.m2 = self.m2 + var * n + delta.square() * self.n * n / tot
        self.n = tot

    @property
    def std(self):
        return float((self.m2 / max(self.n, 1)).sqrt().clamp_min(1e-4)) if self.n > 1 else 1.0


class TrainingEnv:
    def __init__(self, num_envs, cfg, device, seed, random_start=0.7, episode_s=EPISODE_S, loss_cfg=None):
        self.sim = DodgeSim(num_envs, replace(cfg, dr=True), device, seed)
        self.gen = torch.Generator(device=device).manual_seed(1000 + seed)
        self.pool_gen = torch.Generator().manual_seed(5000 + seed)
        self.random_start = random_start
        self.loss = loss_cfg or LossCfg()
        self.max_steps = max(1, round(episode_s * cfg.ctl_hz))
        self.need_hold = math.ceil(HOLD_S * cfg.ctl_hz)
        self.last = torch.zeros(num_envs, 3, 3, device=device)
        self.velocities = torch.zeros(num_envs, self.loss.v_window, 3, device=device)
        self.steps = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.in_goal = torch.zeros_like(self.steps)
        self.prev_clear = torch.empty(num_envs, device=device)

    @torch.no_grad()
    def reset(self, pools, cruise, indices=None):
        sim = self.sim
        n = sim.B if indices is None else indices.numel()
        obs, start, goal, guide = draw(pools, n, self.pool_gen)
        if self.random_start > 0:
            rs = random_starts(obs, start, goal, self.gen)
            use = torch.rand(n, device=sim.dev, generator=self.gen) < self.random_start
            start = torch.where(use[:, None], rs, start)
        if indices is None:
            fresh = sim
            indices = slice(None)
        else:
            # DodgeSim.reset replaces its batched tensors. Share the stateless renderer and DR RNG.
            fresh = copy(sim)
            fresh.B = n
        fresh.reset(obs, start, goal)
        if self.random_start > 0:
            fresh.v[:, 0] = cruise * torch.rand(n, device=sim.dev, generator=self.gen) * use
        if fresh is sim:
            self.guide = guide
        else:
            for key in ("obs", "p", "goal", "v", "a_act", "hist", "wind", "K", "delay",
                        "tau", "drag", "bias", "cam_pitch", "min_clear"):
                getattr(sim, key)[indices] = getattr(fresh, key)
            sim.obs_groups = split_by_type(sim.obs)
            # A pool mixture without all its guides uses the straight-to-goal fallback.
            if self.guide is not None:
                if guide is None:
                    self.guide = None
                else:
                    self.guide[indices] = guide
        self.last[indices] = 0
        self.velocities[indices] = 0
        self.steps[indices] = 0
        self.in_goal[indices] = 0
        self.prev_clear[indices] = obstacle_sdf(fresh.p, fresh.obs) - sim.cfg.r_drone - sim.cfg.r_margin
        if sim.cfg.z_ceil_train > 0:
            self.prev_clear[indices] = torch.minimum(self.prev_clear[indices], sim.cfg.z_ceil_train - fresh.p[:, 2])

    @torch.no_grad()
    def observe(self):
        sim = self.sim
        return depth_proc(sim.render(), pool_of(sim.cfg)), sim.state_vec(self.last, sim.cfg.a_max_xy)

    @torch.no_grad()
    def step(self, action, cruise):
        sim, c = self.sim, self.loss
        clr = sim.step(action)
        self.last = torch.cat([self.last[:, 1:], action[:, None]], 1)
        self.steps += 1
        self.velocities = torch.cat([self.velocities[:, 1:], sim.v[:, None]], 1)
        avg_v = self.velocities.sum(1) / self.steps.clamp(max=c.v_window)[:, None]
        target = target_velocity(sim.p, sim.goal, cruise, self.guide)
        dv = (avg_v - target).norm(dim=-1)
        speed_cost = F.smooth_l1_loss(dv, torch.zeros_like(dv), reduction="none")
        closing = (-torch.cat([self.prev_clear[None], clr]).diff(dim=0) * 135.0 * sim.cfg.substeps).clamp(1, c.vpt_cap)
        self.prev_clear = clr[-1].clone()
        barrier = (closing * (1 - clr / c.barrier_range).relu().square()).mean(0)
        collision = (closing * F.softplus(-32 * (clr + c.col_offset))).mean(0)
        cmd_cost = action.square().sum(-1)
        hit = (clr.amin(0) + c.col_offset <= 0) | (sim.p[:, 2] < 0.1) | (sim.p[:, 2] > Z_CEIL)  # PPO v1 flew over the field
        inside = (sim.p - sim.goal).norm(dim=-1) < GOAL_R
        self.in_goal = torch.where(inside, self.in_goal + 1, 0)
        success = (self.in_goal >= self.need_hold) & ~hit
        terminated = hit | success
        truncated = (self.steps >= self.max_steps) & ~terminated
        floor_cost = (c.speed_floor * target.norm(dim=-1) - avg_v.norm(dim=-1)).relu().square()
        # Same altitude band + lateral corridor as bptt_loss's loss_box. Without it (PPO v1) the policy learned to
        # climb to 3-5 m and fly over the 4 m obstacle field, which BPTT was penalised for.
        z, y = sim.p[:, 2], sim.p[:, 1]
        box_cost = (c.z_lo - z).relu().square() + (z - c.z_hi).relu().square() + (y.abs() - c.y_half).relu().square()
        reward = -(c.coef_v * speed_cost + c.coef_speed_floor * floor_cost + c.coef_obj_avoidance * barrier
                   + c.coef_collide * collision + c.coef_d_acc * cmd_cost + c.coef_box * box_cost)
        # D6: all shaped per-step rewards are <= 0, so a bare -10 on a terminating collision made crashing early the
        # best return (probe: 100 % collisions). A crash now pays the cost of hovering for the rest of the episode
        # (speed-tracking + speed-floor terms at v = 0), so crashing is never better than surviving.
        tnorm = target.norm(dim=-1)
        hover = c.coef_v * F.smooth_l1_loss(tnorm, torch.zeros_like(tnorm), reduction="none") \
            + c.coef_speed_floor * (c.speed_floor * tnorm).square()
        remaining = (self.max_steps - self.steps).clamp_min(0).float()
        reward += SUCCESS_BONUS * success + COLLISION_PENALTY * hit - hit.float() * remaining * hover
        return reward, terminated, truncated


class PPO:
    """Batched rollout and shuffled clipped updates adapted from perchpilot.rl.ppo."""

    def __init__(self, env, rollout=32, lr=3e-4, epochs=5, minibatches=4):
        self.env, self.rollout = env, rollout
        self.epochs, self.minibatches = epochs, minibatches
        self.ac = ActorCritic(env.sim.cfg).to(env.sim.dev)
        self.opt = torch.optim.Adam(self.ac.parameters(), lr=lr)
        self.transitions = 0
        self.gamma = 0.99
        self.ret_rms = RunningStd(env.sim.dev)
        self.ret_acc = torch.zeros(env.sim.B, device=env.sim.dev)
        self.raw_reward_abs = 0.0

    @torch.no_grad()
    def collect(self, pools, cruise):
        depths, states, actions, logps, values = [], [], [], [], []
        rewards, terminals, truncations, timeout_values = [], [], [], []
        for _ in range(self.rollout):
            depth, state = self.env.observe()
            dist, value = self.ac(depth, state)
            raw = dist.sample()
            action = raw.clamp(-1.0, 1.0) * self.ac.actor.a_scale
            r, terminal, truncated = self.env.step(action, cruise)
            self.ret_acc = self.ret_acc * self.gamma + r
            self.ret_rms.update(self.ret_acc)
            self.ret_acc = torch.where(terminal | truncated, torch.zeros_like(self.ret_acc), self.ret_acc)
            self.raw_reward_abs = 0.99 * self.raw_reward_abs + 0.01 * float(r.abs().mean())
            r = (r / self.ret_rms.std).clamp(-10.0, 10.0)
            timeout_value = torch.zeros_like(value)
            finished = (terminal | truncated).nonzero().flatten()
            if finished.numel():
                ids = truncated.nonzero().flatten()
                if ids.numel():
                    final_depth, final_state = self.env.observe()
                    timeout_value[ids] = self.ac.value(final_depth[ids], final_state[ids])
                self.env.reset(pools, cruise, finished)
            depths.append(depth)
            states.append(state)
            actions.append(raw)
            logps.append(dist.log_prob(raw).sum(-1))
            values.append(value)
            rewards.append(r)
            terminals.append(terminal)
            truncations.append(truncated)
            timeout_values.append(timeout_value)
        last_value = self.ac.value(*self.env.observe())
        value = torch.stack(values)
        truncated = torch.stack(truncations)
        next_value = torch.where(truncated, torch.stack(timeout_values), torch.cat([value[1:], last_value[None]]))
        adv, ret = gae(torch.stack(rewards), value, next_value, torch.stack(terminals), truncated)
        self.transitions += adv.numel()
        return tuple(torch.stack(t).flatten(0, 1) for t in (depths, states, actions, logps)) + (adv.flatten(), ret.flatten())

    def update(self, pools, cruise):
        depth, state, raw, logp, adv, ret = self.collect(pools, cruise)
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        totals = torch.zeros(3, device=adv.device)
        batches = 0
        for _ in range(self.epochs):
            for idx in torch.randperm(len(adv), device=adv.device).tensor_split(min(self.minibatches, len(adv))):
                dist, value = self.ac(depth[idx], state[idx])
                ratio = (dist.log_prob(raw[idx]).sum(-1) - logp[idx]).exp()
                policy_loss = -torch.minimum(ratio * adv[idx], ratio.clamp(0.8, 1.2) * adv[idx]).mean()
                value_loss = F.mse_loss(value, ret[idx])
                loss = policy_loss + 0.5 * value_loss - 0.01 * dist.entropy().sum(-1).mean()
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.ac.parameters(), 1.0, error_if_nonfinite=True)
                self.opt.step()
                with torch.no_grad():
                    self.ac.log_std.clamp_(math.log(0.02), 0.0)
                    totals += torch.stack([loss, policy_loss, value_loss])
                batches += 1
        out = dict(zip(("loss", "policy_loss", "value_loss"), (totals / batches).tolist()))
        out.update(ret_std=self.ret_rms.std, raw_reward_abs=self.raw_reward_abs, log_std=float(self.ac.log_std.detach().mean()))
        return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget-min", type=float, default=60.0)
    ap.add_argument("--dev-pool", required=True)
    ap.add_argument("--warm-pool", required=True)
    ap.add_argument("--main-pools", required=True, help="medium_pool.pt[:weight],thin_pool.pt[:weight]")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--num-envs", type=int, default=256)
    ap.add_argument("--rollout", type=int, default=32)
    ap.add_argument("--updates", type=int, default=10**9)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--eval-n", type=int, default=100)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--render-hw", default="48,64")
    ap.add_argument("--calib", type=Path)
    ap.add_argument("--random-start", type=float, default=0.7)
    ap.add_argument("--coef-v", type=float, default=1.0)
    ap.add_argument("--barrier-range", type=float, default=1.0)
    ap.add_argument("--vpt-cap", type=float, default=1e9)
    ap.add_argument("--guide", type=int, default=0)
    ap.add_argument("--curriculum-frac", type=float, default=0.15)
    ap.add_argument("--r-margin", type=float, default=0.0, help="v3: training-only safety margin added to r_drone")
    ap.add_argument("--z-ceil-train", type=float, default=0.0, help="v4: training-only ceiling plane (m) added to clearance")
    ap.add_argument("--margin-mode", choices=["hard", "soft"], default="hard")
    ap.add_argument("--floor-after", type=float, default=-1, help="v3: seconds without the speed floor, then enable it (as BPTT v3)")
    ap.add_argument("--extra-delay", type=float, default=0.0, help="DR: one-sided extra latency U(0, x) s")
    ap.add_argument("--coef-speed-floor", type=float, default=0.0)
    ap.add_argument("--speed-floor", type=float, default=0.5)
    args = ap.parse_args(argv)
    global USE_GUIDE
    USE_GUIDE = bool(args.guide)
    if min(args.num_envs, args.rollout, args.updates, args.eval_every, args.eval_n) < 1:
        ap.error("environment, rollout, update and evaluation counts must be positive")
    if not math.isfinite(args.budget_min) or args.budget_min <= 0 or not 0 <= args.random_start <= 1:
        ap.error("budget must be positive and random-start must be in [0, 1]")
    specs = args.main_pools.split(",")
    if len(specs) != 2:
        ap.error("--main-pools requires medium and thin pools")
    torch.manual_seed(args.seed)
    cfg = SimCfg(render_hw=tuple(map(int, args.render_hw.split(","))), dr_extra_delay_s=args.extra_delay, r_margin=args.r_margin,
                 z_ceil_train=args.z_ceil_train)
    if args.calib:
        calib = json.loads(args.calib.read_text())
        f, latency = calib["fit_ned"], float(calib.get("extra_latency_s", 0.03))
        cfg.K = (f["y"]["K"], f["x"]["K"], f["z"]["K"])
        cfg.delay_s = (f["y"]["delay_s"] + latency, f["x"]["delay_s"] + latency, f["z"]["delay_s"] + latency)
        cfg.tau = (f["y"]["tau"], f["x"]["tau"], max(f["z"]["tau"], 0.02))
    dev = torch.load(args.dev_pool, map_location="cpu", weights_only=True)
    dev_worlds = tuple(dev[k][:args.eval_n] for k in ("obstacles", "start", "goal"))
    if not len(dev_worlds[0]):
        ap.error("--dev-pool is empty")
    warm = [load_pool(args.warm_pool, args.device)]
    main_pools = [load_pool(spec, args.device, w) for spec, w in zip(specs, (0.8, 0.2))]
    env = TrainingEnv(args.num_envs, cfg, args.device, args.seed, args.random_start,
                      loss_cfg=LossCfg(coef_v=args.coef_v, barrier_range=args.barrier_range, vpt_cap=args.vpt_cap,
                                       coef_speed_floor=args.coef_speed_floor, speed_floor=args.speed_floor,
                                       col_offset=args.r_margin if args.margin_mode == "soft" else 0.0))
    ppo = PPO(env, args.rollout, args.lr)
    actor = ppo.ac.actor
    args.out.mkdir(parents=True, exist_ok=True)
    best_path = args.out / "best.pt"
    best, best_transitions, updates, prev_stage = -1.0, 0, 0, None
    budget = args.budget_min * 60
    t0 = time.monotonic()
    floor_coef = env.loss.coef_speed_floor
    if args.floor_after >= 0:
        env.loss.coef_speed_floor = 0.0
    with (args.out / "log.jsonl").open("w", encoding="utf-8") as log:
        while updates < args.updates and (elapsed := time.monotonic() - t0) < budget:
            if args.floor_after >= 0 and env.loss.coef_speed_floor == 0.0 and elapsed >= args.floor_after:
                env.loss.coef_speed_floor = floor_coef
                print(json.dumps(dict(stage_b_at=updates, t=round(elapsed, 1))), flush=True)
            stage = elapsed >= args.curriculum_frac * budget
            pools, cruise = (main_pools, 3.0) if stage else (warm, 2.0)
            if stage != prev_stage:
                env.reset(pools, cruise)
                prev_stage = stage
            stats = ppo.update(pools, cruise)
            updates += 1
            rec = dict(u=updates, t=time.monotonic() - t0, transitions=ppo.transitions, v_cruise=cruise, **stats)
            if updates == 1 or updates % args.eval_every == 0:
                actor.eval()
                ev = evaluate(actor, *dev_worlds, args.device, sim_cfg=cfg)
                actor.train()
                rec["t"] = time.monotonic() - t0
                rec["dev_rate"] = ev["rate"]
                rec["dev_counts"] = {k: ev["outcomes"].count(k) for k in ("success", "collision", "timeout")}
                if ev["rate"] > best:
                    best, best_transitions = ev["rate"], ppo.transitions
                    torch.save(actor.state_dict(), best_path)
                print(json.dumps(rec, allow_nan=False), flush=True)
            log.write(json.dumps(rec, allow_nan=False) + "\n")
            log.flush()
    if updates == 0:
        torch.save(actor.state_dict(), best_path)
    sd = torch.load(best_path, map_location="cpu", weights_only=True)
    c = env.loss
    reward = dict(velocity=-c.coef_v, barrier=-c.coef_obj_avoidance, collision=-c.coef_collide,
                  command_norm_squared=-c.coef_d_acc, box=-c.coef_box, z_band=[c.z_lo, c.z_hi], y_half=c.y_half,
                  success_bonus=SUCCESS_BONUS,
                  collision_penalty=COLLISION_PENALTY, collision_remaining_hover_cost=True, velocity_window=c.v_window,
                  barrier_radius_m=1.0, closing_speed_factor=135.0, collision_softplus_scale=32.0,
                  goal_radius_m=GOAL_R, goal_hold_s=HOLD_S, time_limit_s=EPISODE_S)
    meta = dict(schema="dd-policy-v1", algo="ppo", critic="separate CNN/state MLP + value head (D6)", reward_scaling="divide by running std of discounted return, clip 10", value_coef=0.5,
                obs_layout=[["v", 3], ["goal_dir", 3], ["dist10", 1], ["z", 1], ["last_a", 9]],
                a_max=[cfg.a_max_xy, cfg.a_max_z], dt=1 / cfg.ctl_hz, pool=pool_of(cfg),
                render_hw=cfg.render_hw, git=git_hash(), seed=args.seed, sha256=sha256_state(sd),
                init_from=None, noise="clean", best_dev_rate=best, dev_src=args.dev_pool, warm_pool=args.warm_pool,
                main_pools=args.main_pools, main_pool_weights=[p["w"] for p in main_pools], curriculum_frac=args.curriculum_frac,
                random_start=args.random_start, sim_cfg=asdict(cfg), reward=reward,
                calib=str(args.calib) if args.calib else None, updates=updates, wall_s=time.monotonic() - t0,
                budget_min=args.budget_min, transitions=ppo.transitions, best_transitions=best_transitions)
    (args.out / "policy.json").write_text(json.dumps(meta, indent=1, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
