# Case study: avoiding obstacles at 3 m/s with one RGB camera

This note explains why DiffDodge-RGB is built the way it is, what the measurements show, and what they do not show. Every number comes from the [README](../README.md) or from the analysis scripts in this repository. All flights are simulated (PX4 SITL + Gazebo).

## The problem

A quadrotor must fly 25 m from the start `(1, 0, 1.5)` to the goal `(26, 0, 1.5)` through a random obstacle field (cylinders, boxes and spheres, three densities) at 3 m/s. The arena is 32 m × 12 m with a 4 m ceiling. Flying above the ceiling counts as a collision, and the policy is trained to stay in an altitude band of 0.8–2.5 m. The only sensor is one RGB camera, and no map and no truth pose are given to the policy.

## The approach

```
RGB 320×240 ─► Depth Anything V2 (fine-tuned) ─► 12×16 depth grid ─┐
                                                                    ├─► CNN + MLP actor ─► acceleration command (15 Hz)
state: velocity, goal direction, distance, z, last 3 actions ──────┘
```

**A depth grid between the camera and the policy.** The actor sees a coarse 12×16 depth grid (three convolution layers, then an MLP), not raw pixels. One consequence is that the same actor can also be fed ground-truth depth. That "oracle" run shows what the policy can do with perfect perception.

**Why differentiate through the simulator.** `diffdodge/sim.py` is a batched point-mass quadrotor written in PyTorch. Control runs at 15 Hz with four physics substeps. The commanded acceleration passes through a pure delay and a first-order lag. The loss is computed on the whole trajectory:

- a velocity-tracking term toward the target velocity,
- a barrier on clearance that is weighted by closing speed, and a stiff collision term,
- an altitude-band and corridor term,
- small penalties on acceleration and jerk.

Gradients flow back through every simulation step into the actor (backpropagation through time, BPTT). Following DiffPhysDrone, the gradient is attenuated per control step, and rendering carries no gradient. Obstacle distances come from a signed-distance function whose gradient is covered by a unit test, because a hard "hit / no hit" test has no useful gradient.

**Comparison.** PPO trains the same actor with the same loss-derived reward and the same time budget. This isolates the training method.

## What the evaluation shows

Sealed test set, 60 worlds, PX4 SITL:

| System | Success | 95 % Wilson interval |
|---|---|---|
| Oracle (ground-truth depth) | 40/60 (66.7 %) | 54.1–77.3 % |
| RGB, BPTT | 25/60 (41.7 %) | 30.1–54.3 % |
| RGB, PPO | 22/60 (36.7 %) | 25.6–49.3 % |
| Follow-the-gap baseline | 20/60 (33.3 %) | 22.7–45.9 % |

- **Perception is the clear gap.** The oracle succeeds where RGB fails in 21 worlds, and the reverse happens in 6 (exact McNemar, one-sided p = 0.003, not corrected for multiple comparisons).
- **The training-method gap is not established.** The pre-registered paired tests of RGB BPTT against follow-the-gap, against PPO and against the earlier BPTT version all have Holm-adjusted p ≈ 0.66. In the simulator alone, BPTT reaches 76.7 ± 5.8 % and PPO 62.8 ± 7.9 % (3 seeds each), and BPTT reaches 80 % on the dev set sooner (mean 2,115 s vs 2,863 s, exact Mann–Whitney p = 0.20 with 3 + 3 seeds). These are encouraging but small-sample results.

## Where it fails

**Depth overestimates distance to nearby obstacles.** Fine-tuned Depth Anything V2 often reads a near obstacle as farther away than it is. The error model in `diffdodge/noise.py` uses an empirical miss magnitude of about 1.75× for these cases. The policy then believes there is room that does not exist.

**A depth correction recovers part of the gap on development worlds.** On 80 new development worlds with the same policy (one SITL batch):

| Depth input | Success | Collisions |
|---|---|---|
| Raw DA2 depth | 45.0 % | 43 |
| Fixed offset of 0.1 m | 57.5 % | 32 |
| Conformal calibration, α = 0.05 | 65.0 % | 19 |

The pre-registered comparison (conformal α = 0.1 better than the 0.1 m offset) was **not** met (p = 0.50). The choice α = 0.05 was made after seeing these worlds, so it needs confirmation on new ones, which is in progress.

**Failures are not only about depth.** `python -m diffdodge.failure_modes` classifies each failed flight from its trajectory and the world geometry. On the 30 SITL worlds of the first test split (earlier policy versions), the most frequent class for every system, the oracle included, was clipping the top of an obstacle:

| System | Failed runs | Top of obstacle | Outside camera view, seen earlier | Inside camera view | Ground | Timeout |
|---|---|---|---|---|---|---|
| Oracle | 13 | 6 | 2 | 3 | 0 | 2 |
| RGB (BPTT) | 18 | 9 | 6 | 1 | 1 | 1 |

"Seen earlier" means the obstacle was in the 90° field of view within 5 m during the previous 2 s, yet was outside the view at contact. RGB policies have more of these than the oracle (6 vs 2). One reading is that the policy has no memory beyond its last three actions, so an obstacle that leaves the field of view is forgotten. This is a hypothesis; no experiment here tests it.

## What this does not claim

- **No real flight.** Everything runs in simulation, including the camera images.
- **The depth-calibration results come from development worlds**, and TinyGrid (a small depth network, 1.5–1.7 ms on GPU) has been evaluated offline only, not flown in SITL.
- **Numbers come from the author's data directory.** Weights, checkpoints and world pools are not in this repository, so the SITL results cannot be reproduced from the repository alone. The unit tests (run on CPU in CI) and the analysis scripts can be run from the repository.

## Possible next steps

1. Confirm conformal α = 0.05 on a fresh set of worlds and report the paired test.
2. Test the memory hypothesis: give the policy a few past depth grids and check whether the "seen earlier" failures drop.
3. Fly TinyGrid in SITL to see whether the offline coverage gain survives closed-loop control.
4. Collect real RGB images to measure how far the simulated depth error is from reality.
