# DiffDodge-RGB

[![Tests](https://github.com/David-Trinh-05/diffdodge-rgb/actions/workflows/ci.yml/badge.svg)](https://github.com/David-Trinh-05/diffdodge-rgb/actions/workflows/ci.yml)

Learning a high-speed obstacle-avoidance policy (speed command 3–5 m/s) for a quadrotor from **a single RGB camera**.

RGB images go through **Depth Anything V2** (fine-tuned on Gazebo images) to produce a depth map, which is then corrected by a **per-depth-bin quantile calibration** (split-conformal style) because monocular depth places nearby obstacles too far away. A small CNN turns the depth into an acceleration command. The network is trained in two ways for comparison:

- **BPTT:** backpropagation through a hand-written differentiable physics simulator (`diffdodge/sim.py`).
- **PPO:** reinforcement learning with the same loss/reward and the same time budget.

The policy is evaluated in closed loop with **PX4 SITL v1.15.4 + Gazebo Harmonic + ROS 2 Jazzy**.

**Latest version:** a 1.68 M-parameter vision network replaces Depth Anything V2 and learns together with the policy inside the simulator. On sealed test set 7, RGB only, success rises from 56 % to 76 % ([results](#results)).

For real cameras, the depth can also be **anchored per frame to sparse visual-inertial odometry (VIO) points** before the calibration. This was checked offline on public RealSense D435i images (VOID) and in closed loop in SITL.

```
RGB 320×240 ─► DA2 (518×700, fp16) ─► d' = d / q(d) ─► 12×16 depth grid ─┐
                                                                          ├─► Actor CNN ─► a_cmd (15 Hz) ─► PX4 offboard
state: velocity, goal direction, distance, z, last 3 actions ─────────────┘
```

Read the [case study](docs/case-study.md) for the design reasoning, the results with their statistical tests, and where the system fails.

## Reproduce the results on CPU

**Paired flight analysis and student policies.** I re-scored 373 simulation records, trained six compact controllers and tested their sensitivity to older depth frames. The compact actors use **65,451 parameters** versus 521,283 for the teacher. Their seed-zero CPU inference p95 fell from 205 to 101–102 µs. Completion fell from 87/100 to 82–85/100 across the six students in the point-mass simulator.

~~~sh
python -m pip install numpy
python -m experiments.paired
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m experiments.replay_student --limit 2 --strict
~~~

[Attempt records](results/replay/flights.jsonl) · [Per-world scores](results/replay/paired.json) · [Distillation](experiments/distill.py) · [Delay experiment](experiments/stale_depth.py)

## Demo

SITL flight trajectories seen from above (darker obstacles are taller) and altitude along x; the dashed circle is the goal.

**test2_0017** — BPTT-RGB, PPOv2-RGB, baseline B2 (follow-the-gap), B1 (potential field):

![test2_0017](demo/demo_test2_0017.gif)

**dev_800325** — same policy and same DA2, only the depth handling differs: raw depth and a fixed 0.1 m offset collide; both conformal calibrations reach the goal:

![dev_800325](demo/demo_devF_800325.gif)

**test_0003** — oracle (ground-truth depth), RGB-clean, RGB-PPO v1, B1:

![test_0003](demo/demo_test1_test_0003.gif)

Original videos: [`demo/demo_devF_800325.mp4`](demo/demo_devF_800325.mp4), [`demo/demo_test2_0017.mp4`](demo/demo_test2_0017.mp4), [`demo/demo_test1_test_0003.mp4`](demo/demo_test1_test_0003.mp4).

## Repository layout

| Directory | Contents |
|---|---|
| `diffdodge/` | Differentiable simulator, world generator, policy, losses, BPTT/PPO training, sim evaluation, DA2 (inference + fine-tuning), DAgger |
| `diffdodge/gz/models/` | Gazebo models: x500 with an RGB-D camera, image-capture rig |
| `diffdodge/tests/` | Unit tests (`pytest`) |
| `diffdodge_ros/` | ROS 2 node for PX4 offboard control, SITL evaluation runner, SITL up/down scripts |
| `scripts/` | Evaluation runs, test-protocol locking, paired analysis (McNemar), experiment pipelines, `make_demo_video.py` (renders the demo videos from logged SITL traces) |
| `scripts/r19/` | Camera-mount diagnosis (sim vs SITL image parity), policy fine-tuning variants, devI / test5 runs, locking and paired analysis |
| `scripts/r20/` | VIO-anchored RGB arm for SITL (anchoring module, ROS 2 node, evaluator, margin fitting), test6 locking and analysis |
| `scripts/r21/` | RGB renderer matched to Gazebo, RGB-in-the-loop evaluation and training, speed policy, end-to-end network, corrected dynamics, devI / test7 runs, locking and analysis |
| `scripts/real/` | Real-camera depth checks: RealSense D435 tools and the evaluation on public D435i data (VOID), with and without VIO anchoring |
| `demo/` | SITL flight demos |

## Installation

- Python 3.12, PyTorch (CUDA), `transformers`, `numpy`, `opencv-python`, `pytest`.
- For SITL: PX4-Autopilot v1.15.4, Gazebo Harmonic, ROS 2 Jazzy, `ros_gz_bridge`, Micro XRCE-DDS Agent.
- The default data path is `/home/sup/data/diffdodge` (worlds, checkpoints, DA2 weights). Most scripts read the `DATA` environment variable; `diffdodge/noise.py` reads `DD_ERR_DIR`, and a few analysis scripts still hard-code the default path.

## Usage

```bash
# Generate worlds
python -m diffdodge.worlds --split dev --n 100 --out $DATA/worlds

# Train BPTT (60 minutes on a GPU)
python -m diffdodge.train_bptt --device cuda --budget-min 60 --seed 0 --out $DATA/ckpt/bptt_s0 \
  --dev-pool $DATA/worlds/dev_pool.pt --main-pools $DATA/worlds/train_medium_pool.pt

# Evaluate in simulation
python -m diffdodge.eval_sim --policy $DATA/ckpt/bptt_s0 --pool $DATA/worlds/dev_pool.pt \
  --split dev --system bptt_clean --train-seed 0 --device cuda --out runs/sim

# Evaluate in SITL (PX4 + Gazebo), paired comparison of several systems in one batch
bash scripts/v3/sitl_dev.sh runs/sitl 60 oracle=$DATA/ckpt/bptt_s0 rgb_clean=$DATA/ckpt/bptt_s0
python scripts/v3/paired_filtered.py runs/sitl oracle rgb_clean

# Unit tests
python -m pytest -q diffdodge/tests
```

Flight-time depth options (dev/train splits only):

- `--depth-xform-for SYSTEM=A,DELTA`: the policy sees depth `A·d − DELTA`.
- `--depth-conformal-for SYSTEM=FILE:ALPHA`: conformal depth calibration (below).
- `--da2-for SYSTEM=CKPT`: per-system depth model; a TinyGrid checkpoint is accepted in place of DA2.

### Conformal depth calibration

Monocular depth tends to place nearby obstacles too far away. `scripts/v7/conformal_depth.py` fits, on held-out in-flight frames, one factor per predicted-depth bin: the (1 − α) quantile of predicted/true depth over grid cells with an obstacle within 4 m. At flight time the node uses `d' = d / q(d)`, so that at least a fraction 1 − α of nearby obstacle cells are not predicted farther than they are. The factors are non-increasing in depth, so the correction commutes with the min-pooling that builds the policy grid; bins at 4 m and beyond are left unchanged (free space does not shrink).

```bash
python scripts/v7/conformal_depth.py --da2 $DATA/da2/ft_v3b/best.pt --alphas 0.1 0.05 --out $DATA/da2/conformal.json
EVAL_EXTRA="--depth-conformal-for rgb_gauss=$DATA/da2/conformal.json:0.05" \
  bash scripts/v3/sitl_dev.sh runs/sitl 80 rgb_clean=$DATA/ckpt/v4c32_s0 rgb_gauss=$DATA/ckpt/v4c32_s0
```

### TinyGrid

`diffdodge/tinygrid.py`: a MobileNetV3-Small backbone (1.66 M parameters) reads RGB at 384×512 so that its stride-32 feature map is exactly the 12×16 policy grid, and a small head regresses the grid observation directly. An asymmetric Huber loss penalises predicting an obstacle farther than it is three times more than predicting it nearer.

```bash
python -m diffdodge.tinygrid train --out $DATA/da2/tinygrid_w3 --w-far 3
python -m diffdodge.tinygrid eval --ckpt $DATA/da2/tinygrid_w3/best.pt
```

### VIO scale anchoring

On real images the scale error of monocular depth changes from scene to scene, so a margin fitted in simulation does not transfer by itself. `scripts/r20/anchor.py` aligns each DA2 frame to up to 150 sparse VIO points with metric depth (inverse-depth fit `1/z = a/d + b`, Huber IRLS) and then applies the per-bin margin as before. Frames with fewer than 10 points keep the DA2 depth. The policy is unchanged.

```bash
# Public VOID release (RealSense D435i): read the zip index, fetch only the listed frames, predict, score
python -m scripts.real.void_zip list $DATA/real_void/index.json
python -m scripts.real.void_anchor_b2 select
python -m scripts.real.void_zip fetch $DATA/real_void/index.json $DATA/real_void/names_b2.txt $DATA/real_void/raw
python -m scripts.real.void_anchor_b2 predict --threads 8
python -m scripts.real.void_anchor_b2 score --out results/void_anchor_b2.json

# SITL: margins for anchored depth, then a paired batch with and without anchoring (same policy)
python -m scripts.r20.calib_anchor
MANIFEST=$DATA/worlds/manifest.lock DA2=$DATA/da2/ft_v3b/best.pt \
EVAL_EXTRA="--pair-depth 1 --depth-conformal-for rgb_ppo=$DATA/da2/conformal.json:0.1 --depth-conformal-for rgb_anchor=$DATA/da2/conformal_ft_v3b_anchor150.json:0.1" \
  bash scripts/r20/sitl_anchor.sh runs/sitl 200 rgb_ppo=$DATA/ckpt/r19_camz26c38_s0 rgb_anchor=$DATA/ckpt/r19_camz26c38_s0
```

### Flight dashboard

`diffdodge_ros/dashboard.py` (standard library only, Server-Sent Events) shows the top-down map with obstacles and trajectory, the altitude profile, the 12×16 depth grid the policy sees, speed and command history, and flight status. It reads the node's logs only.

```bash
python -m diffdodge_ros.dashboard --replay runs/sitl/runs/<world>__<system>   # replay one flight
python -m diffdodge_ros.dashboard --live runs/sitl                            # follow a running batch
# open http://127.0.0.1:8765  (append #snapshot to draw the whole flight at once)
```

## Results

**Main result: sealed test set 4 (test4, 98 paired worlds, SITL).** Both RGB arms used the same policy and fine-tuned DA2, changing only the flight-time depth calibration (α = 0.05). The oracle supplied ground-truth depth to the same policy. The protocol was frozen before world generation. The first pass covered 100 worlds. The overload rule called for one repeat of 24 RGB pairs and 25 oracle runs.

| System | Success | 95 % Wilson | Collisions | Timeouts | Safety aborts |
|---|---|---|---|---|---|
| RGB, raw DA2 depth | 41/98 (41.8 %) | 32.6–51.7 % | 56 | 1 | 0 |
| **RGB + depth calibration, α = 0.05** | **56/98 (57.1 %)** | 47.3–66.5 % | 24 | 17 | 1 |
| Oracle (ground-truth depth, reference) | 59/98 (60.2 %) | 50.3–69.3 % | 33 | 6 | 0 |

The pre-registered one-sided exact McNemar test had **23 calibrated-only wins and 8 raw-only wins**, p = 0.005337. The difference was +15.3 percentage points (paired Newcombe 95% interval +4.3 to +25.7). First passes alone gave p = 0.002962. Calibration reduced collisions from 56 to 24 while timeouts rose from 1 to 17. Fourteen original collisions became timeouts. Top contacts accounted for 15 of the 24 remaining collisions.

The oracle and RGB exclusions differed. Across the 96 common worlds, raw RGB, calibrated RGB and the oracle completed 40, 56 and 57 respectively. The 70% development gate and the 80% target went unmet. [Original scorer](scripts/v7/analyze_test4.py) · [Per-world scores](results/replay/paired.json)

**Camera-mount fix (R19; dev set devI and sealed test set 5, 100 worlds each, SITL).** After test4, the policy's frames were rebuilt from 58 logged SITL flights at the true PX4 pose. This, together with the PX4 model offsets, showed that in Gazebo the camera sits 0.26 m above the pose the policy receives, while every training run assumed about 0.02 m. From higher up, box tops look lower than they are, so the policy flew too close over them. On 120 dev worlds, the simulator with the Gazebo camera reproduces SITL's overhead collisions exactly (21 vs 21, against 2 with the training camera). The policy was fine-tuned with the camera at (0.33, 0, 0.26) m and a 3.8 m training ceiling, and the RGB system now uses the α = 0.1 table. Tests: pre-registered, one-sided exact McNemar, Holm over the two hypotheses; devI first, then the sealed set.

| Set | Hypothesis | Old | New | Only new / only old | One-sided p | Difference (Newcombe 95 %) |
|---|---|---|---|---|---|---|
| devI | Oracle: new policy > old policy | 60/100 | 76/100 | 20 / 4 | 0.0008 | +16.0 (+6.6 to +25.0) |
| devI | RGB: new system > test4 system | 63/100 | 55/100 | 10 / 18 | 0.96 | −8.0 (−18.1 to +2.4) |
| test5 | Oracle: new policy > old policy | 70/100 | **82/100** | 20 / 8 | **0.018** | +12.0 (+1.6 to +22.2) |
| test5 | RGB: new system > test4 system | 57/100 | 66/100 | 22 / 13 | 0.088 | +9.0 (−2.6 to +20.3) |

- **Ground-truth depth:** the fix is clear. On test5, collisions drop from 20 to 4 and no overhead collision is left.
- **RGB:** the new system is not significantly better. Over both sets it collides head-on more often (13 vs 3), which suggests the α = 0.1 margin is too narrow for DA2's real errors.

**RGB only, the altitude blind spot and end-to-end learning (R21; sealed test set 7, 200 worlds, SITL).** After the camera fix, the RGB system still lagged behind ground-truth depth. Replaying the camera at 398 poses that PX4 had flown shows why: the policy now climbs higher, but the depth network was never trained on a picture taken above 3.23 m. The share of near cells placed more than 1.5 times too far grows from 1.7 % below 2 m to 24.5 % above 3.4 m, and 18 of 27 collisions happened just above 3 m.

Two changes were made in the same differentiable simulator, which now renders the RGB picture as Gazebo does (mean grey-level difference 0.3 of 255 at those poses):
- **Speed policy:** the policy receives a speed command and flies at 5 m/s; depth network and margin stay as they were.
- **End-to-end:** a 1.68 M-parameter vision network and the policy learn together. The gradient of the flight loss goes through the dynamics to the policy and to the depth grid, and from there into the network. It does not pass through the renderer.

The simulator was then corrected: replaying logged PX4 commands showed that it lacked the lift gained when tilting, and the rotors, which touch obstacles before the scored sphere does. Both systems were trained further in the corrected version, and a rule written in advance (440 development worlds) chose which version flies: the further-trained one for the speed policy, the earlier one for the end-to-end pair.

| System (RGB only) | Success | 95 % Wilson | Collisions | Timeouts | Straight-line speed | Latency p95 |
|---|---|---|---|---|---|---|
| Previous system | 113/200 (56.5 %) | 49.6–63.2 % | 48 | 25 | 1.8 m/s | 42 ms |
| Speed policy + DA2 | 143/200 (71.5 %) | 64.9–77.3 % | 31 | 19 | 2.3 m/s | 42 ms |
| **End-to-end** | 151/200 (75.5 %) | 69.1–80.9 % | 38 | 11 | 2.3 m/s | 17 ms |

- **Both pre-registered hypotheses pass** (one-sided exact McNemar, Holm at 0.05). Speed policy against the previous system: 143 vs 115, +14.0 (+6.4 to +21.4) points, p = 0.0002. End-to-end: 151 vs 113, +19.0 (+11.0 to +26.6) points, p < 0.0001. The previous system has two counts because each test replaces only the worlds overloaded in its own pair.
- **Protocol:** rules, code and weights were hashed before the worlds were generated. 7 worlds were flown again under the overload rule; 0 and 0 pairs were dropped. First passes alone give +15.5 (+7.7 to +23.0) and +20.0 (+12.1 to +27.5).
- **Between the two new systems:** +3.5 (−3.6 to +10.5) points in favour of end-to-end (descriptive).
- **Controls of the end-to-end learning.** In the corrected simulator (340 development worlds, two seeds), the same start gives 255 successes without further training, 265 and 250 when only the policy learns with true depth, 276 and 271 when only the policy learns with RGB, and 281 and 280 when both learn. End-to-end against no further training: +7.5 points, +4.1 to +10.9. Of the single steps, the clear one is learning with the RGB picture instead of true depth. Cutting the flight gradient out of the vision network changes the result by +0.1 points (−2.4 to +2.7), so no benefit of that gradient was measured.

Scripts: `scripts/r21/`.

**VIO scale anchoring (R20): real RealSense D435i images (VOID).** On public D435i sequences, the fine-tuned DA2 does not transfer because its scale error changes from scene to scene. Without anchoring, the margins fitted in Gazebo leave 40 % of near cells shrunk to less than half their true depth. The anchoring configuration was chosen on 21 sequences with a rule written in advance, then frozen by hash before the test data were downloaded. It was run once on 35 unseen sequences (1,050 frames, including VOID's 8 official test sequences). The table covers cells with true depth below 4 m under the assumed VIO noise "mod", with 95 % bootstrap CIs over sequences:

| Depth | Margin | Coverage (d' ≤ d) | Over-shrink (d' < d/2) | AbsRel before margin |
|---|---|---|---|---|
| DA2 fine-tuned, not anchored | fitted in Gazebo (current) | 0.866 (0.827–0.900) | 0.401 (0.343–0.461) | 0.358 |
| **DA2 fine-tuned + 150 VIO points** | **fitted in Gazebo** | **0.901 (0.871–0.928)** | **0.091 (0.064–0.122)** | 0.211 |
| DA2 fine-tuned + 150 VIO points | fitted on real frames | 0.947 (0.930–0.964) | 0.142 (0.112–0.174) | 0.211 |

- **Pre-registered criterion:** for the Gazebo-fitted margin, coverage ≥ 0.85 and over-shrink ≤ 0.20. It is met with anchoring and not without it.
- **Caveat:** the depths of VOID's "VIO" points turned out to equal the D435i depth (only the point locations come from VIO). Per-point noise, outliers and a per-frame scale error were therefore added. Real VIO has not been run yet.

**VIO scale anchoring in closed loop (sealed test set 6, 200 worlds, SITL).** This set compares the new RGB system with and without anchoring; the protocol was hashed before the worlds were generated.
- **Anchor points:** Shi-Tomasi corners, with depth taken from the same-stamp Gazebo depth image plus the same noise.
- **Margins:** the anchored arm's margins were refitted on the same 2,500 flight frames as the stored ones.

| System | Success | 95 % Wilson | Collisions | Timeouts |
|---|---|---|---|---|
| RGB, new system | 118/197 (59.9 %) | 52.9–66.5 % | 51 | 23 |
| **RGB + 150 VIO points** | **122/197 (61.9 %)** | 55.0–68.4 % | 42 | 28 |

The other failures are flights above the 4 m ceiling (5 and 3) and safety aborts (0 and 2).
- **Paired result:** +2.0 points (Newcombe 95 % CI −5.8 to +9.8). Only the anchored arm succeeds in 33 worlds, only the unanchored arm in 29.
- **Tests:** the pre-registered non-inferiority test (lower bound > −10 points) passes. Superiority (one-sided exact McNemar) is not shown: p = 0.35.
- **Dropped pairs:** three pairs were dropped because a run was still overloaded after its one rerun. Keeping every first-pass run gives +2.5 (−5.3 to +10.2).
- **In flight:** anchoring makes the margin more accurate on both sides (near cells, frames with a same-stamp Gazebo depth image). Coverage is 0.880 vs 0.841 and over-shrink 0.022 vs 0.079.
- **Cost:** anchoring takes 5.1 ms on the CPU (p95, median over runs). Frame-to-command latency p95 has a median of 43 ms vs 41 ms.

Scripts: `scripts/real/void_anchor*.py`, `scripts/r20/`.

**Sealed test set 3 (test3, 60 worlds, SITL):**

| System | Success |
|---|---|
| Oracle (ground-truth depth) | 40/60 (66.7 %) |
| RGB (DA2 + BPTT) | 25/60 (41.7 %) |
| RGB (DA2 + PPO) | 22/60 (36.7 %) |
| Follow-the-gap baseline | 20/60 (33.3 %) |

BPTT reaches 80 % success on the simulated dev set faster than PPO (mean 2,115 s vs 2,863 s; 3/3 vs 2/3 seeds; exact one-sided Mann–Whitney p = 0.20 with 3 + 3 seeds).

Pre-registered paired comparisons on the same 60 sealed worlds (one-sided exact McNemar, Holm correction over the three tests). "v2" is the earlier BPTT policy.

| Comparison (A vs B) | Only A succeeds | Only B succeeds | p | Holm p |
|---|---|---|---|---|
| RGB BPTT vs RGB BPTT v2 | 12 | 9 | 0.332 | 0.664 |
| RGB BPTT vs follow-the-gap | 16 | 11 | 0.221 | 0.663 |
| RGB BPTT vs RGB PPO | 18 | 15 | 0.364 | 0.664 |

None of the three differences is significant. The gap to the oracle is clear: the oracle succeeds where RGB fails in 21 worlds and the reverse happens in 6 (secondary comparison, not corrected, p = 0.003). In the simulator on the same 60 worlds, BPTT reaches 76.7 ± 5.8 % and PPO 62.8 ± 7.9 % (3 seeds each, mean ± SD; follow-the-gap 53.3 %, one run; no test applied). Reproduce the tables with `python scripts/v3/analyze_test3.py --data $DATA` (the generated table headings are in Vietnamese).

**Post-test3 exploration (180 new dev worlds, SITL, paired):**

| Configuration | Success |
|---|---|
| RGB baseline | ≈ 45 % |
| RGB + 0.1 m depth offset at flight time | ≈ 54–56 % |
| Oracle (same policy) | ≈ 67–72 % |

The main bottleneck of the RGB system is that monocular depth overestimates the distance to nearby obstacles; with perfect depth, the policy's ceiling is about 70 % in SITL.

**Depth calibration and TinyGrid (new dev worlds devF, 80 worlds × 4 configurations, one SITL batch, same policy):**

| Configuration | Success | Collisions | One-sided McNemar vs raw |
|---|---|---|---|
| Raw DA2 depth | 36/80 (45.0 %) | 43 | — |
| Fixed offset δ = 0.1 m | 46/80 (57.5 %) | 32 | p = 0.011 |
| Conformal α = 0.1 | 47/80 (58.8 %) | 21 | p = 0.022 |
| Conformal α = 0.05 | 52/80 (65.0 %) | 19 | p = 0.0035 |

The pre-registered primary comparison (α = 0.1 better than δ = 0.1 m) was not met (p = 0.50). α = 0.05 was chosen after seeing devF, so it was confirmed, pre-registered, on 80 new dev worlds (devG) before test4 was generated: 37/80 → 51/80, p = 0.005. A stricter α = 0.02 does not reduce collisions further and nearly doubles timeouts.

Offline, on 476 held-out in-flight frames (coverage = fraction of grid cells with an obstacle within 4 m that are not predicted farther than they are):

| Depth model | Coverage | Near AbsRel | Latency (GPU / CPU) |
|---|---|---|---|
| DA2-Small, fine-tuned | 0.643 | 0.379 | ~35 ms / — |
| DA2 + conformal α = 0.05 | 0.945 | 0.537 | — |
| TinyGrid, symmetric loss | 0.736 | 0.287 | 1.5 / 6.7 ms |
| TinyGrid, asymmetric loss | 0.853 | 0.305 | 1.7 / 9.3 ms |

On 80 new dev worlds (devH), the pre-registered criterion (TinyGrid + calibration no more than 10 points worse than DA2 + calibration) was **not met**: 36/80 vs 44/80. Calibration on top of TinyGrid hurts (timeouts 8 → 21) because its asymmetric loss is already conservative. Raw TinyGrid reaches 43/80 with an end-to-end p95 latency of 14.8 ms against 40.5 ms, so it remains an option for hardware without a GPU; the main configuration keeps DA2.

## Limitations

- **No real flight.** Every flight is PX4 SITL in Gazebo. The only real-camera evidence is offline, on public RealSense D435i sequences (VOID). There, the depths of the VIO points are D435i depth plus simulated noise, not the output of a real VIO.
- **Absolute success is limited.** The best sealed RGB result is 75.5 % (test7, end-to-end). The end-to-end network has only seen flat-coloured simulated pictures, so it cannot be used on a real camera yet. With ground-truth depth the policy of the previous system reaches 82 % on test5. Before the fix, on test4, calibrated RGB succeeded in 57.1 % of worlds and the oracle in 60.2 %; both inputs still produced top contacts and timeouts. On test3 the RGB system succeeded in 41.7 % of worlds against 66.7 % for the oracle. The 95 % Wilson intervals of RGB (30–54 %) and follow-the-gap (23–46 %) overlap, and none of the three paired SITL comparisons is significant after Holm correction (smallest p = 0.66). The sealed set does not show that the BPTT policy beats follow-the-gap, PPO or the earlier version; only the gap to the oracle is clear.
- **BPTT vs PPO rests on 3 seeds each.** The time-to-80 % comparison (2,115 s vs 2,863 s, p = 0.20) is a small-sample result.
- **The post-test3 table is approximate.** It uses dev worlds, not a sealed set, and is given as ranges. The 0.1 m depth offset was not re-validated on a sealed set.
- **Scope of reproduction.** Compact records and two new student models are public. Recreating the original flights requires external DA2 weights, the teacher checkpoint and SITL setup.
- **Coverage is measured, not guaranteed.** Grid cells within one image, and consecutive frames, are correlated, so the split-conformal exchangeability assumption does not strictly hold; the 0.945 coverage is an empirical figure on held-out frames.
- **Calibration trades collisions for timeouts** (1 → 17 on test4). A per-cell adaptive margin was tried offline and shrank the margin by at most about 8 % while lowering near-range coverage, so it was not flown.
- **CI runs CPU tests, checks the paired table and simulates two development worlds per student.** SITL evaluation needs PX4, Gazebo, ROS 2 and a GPU, so it is not run in CI.
