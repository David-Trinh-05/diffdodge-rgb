# DiffDodge-RGB

Learning a high-speed (3 m/s) obstacle-avoidance policy for a quadrotor from **a single RGB camera**.

RGB images go through **Depth Anything V2** (fine-tuned on Gazebo images) to produce a depth map. A small CNN turns the depth into an acceleration command. The network is trained in two ways for comparison:

- **BPTT:** backpropagation through a hand-written differentiable physics simulator (`diffdodge/sim.py`).
- **PPO:** reinforcement learning with the same loss/reward and the same time budget.

The policy is evaluated in closed loop with **PX4 SITL v1.15.4 + Gazebo Harmonic + ROS 2 Jazzy**.

```
RGB 320×240 ─► DA2 (518×700, fp16, ~35 ms) ─► 12×16 depth grid ─┐
                                                                ├─► Actor CNN ─► a_cmd (15 Hz) ─► PX4 offboard
state: velocity, goal direction, distance, z, last 3 actions ───┘
```

## Demo

SITL flight trajectories seen from above (darker obstacles are taller) and altitude along x; the dashed circle is the goal.

**test2_0017** — BPTT-RGB, PPOv2-RGB, baseline B2 (follow-the-gap), B1 (potential field):

![test2_0017](demo/demo_test2_0017.gif)

**test_0003** — oracle (ground-truth depth), RGB-clean, RGB-PPO v1, B1:

![test_0003](demo/demo_test1_test_0003.gif)

Original videos: [`demo/demo_test2_0017.mp4`](demo/demo_test2_0017.mp4), [`demo/demo_test1_test_0003.mp4`](demo/demo_test1_test_0003.mp4).

## Repository layout

| Directory | Contents |
|---|---|
| `diffdodge/` | Differentiable simulator, world generator, policy, losses, BPTT/PPO training, sim evaluation, DA2 (inference + fine-tuning), DAgger |
| `diffdodge/gz/models/` | Gazebo models: x500 with an RGB-D camera, image-capture rig |
| `diffdodge/tests/` | Unit tests (`pytest`) |
| `diffdodge_ros/` | ROS 2 node for PX4 offboard control, SITL evaluation runner, SITL up/down scripts |
| `scripts/` | Evaluation runs, test-protocol locking, paired analysis (McNemar), experiment pipelines |
| `demo/` | SITL flight demos |

## Installation

- Python 3.12, PyTorch (CUDA), `transformers`, `numpy`, `opencv-python`, `pytest`.
- For SITL: PX4-Autopilot v1.15.4, Gazebo Harmonic, ROS 2 Jazzy, `ros_gz_bridge`, Micro XRCE-DDS Agent.
- The default data path is `/home/sup/data/diffdodge` (worlds, checkpoints, DA2 weights); edit the scripts if you store data elsewhere.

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

Flight-time option (dev/train splits only): `--depth-xform-for SYSTEM=A,DELTA` makes the policy see depth `A·d − DELTA`.

## Results

**Sealed test set (test3, 60 worlds, SITL):**

| System | Success |
|---|---|
| Oracle (ground-truth depth) | 40/60 (66.7 %) |
| RGB (DA2 + BPTT) | 25/60 (41.7 %) |
| RGB (DA2 + PPO) | 22/60 (36.7 %) |
| Follow-the-gap baseline | 20/60 (33.3 %) |

BPTT reaches 80 % success on the simulated dev set faster than PPO (mean 2,115 s vs 2,863 s; 3/3 vs 2/3 seeds).

**Post-test3 exploration (180 new dev worlds, SITL, paired):**

| Configuration | Success |
|---|---|
| RGB baseline | ≈ 45 % |
| RGB + 0.1 m depth offset at flight time | ≈ 54–56 % |
| Oracle (same policy) | ≈ 67–72 % |

The main bottleneck of the RGB system is that monocular depth overestimates the distance to nearby obstacles; with perfect depth, the policy's ceiling is about 70 % in SITL.
