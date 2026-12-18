# What changes when a drone sees less or sees late?

I re-scored the original test4 flight logs and trained six smaller policies in a separate simulator. They answer different questions. The SITL experiment measures how changing depth calibration affected a fixed controller. The second measures what a smaller controller gives up and how additional camera delay changes its behavior.

![Recorded SITL outcomes and simulated success versus extra depth delay](learning.png)

## 1. Where did the 32 fewer collisions go?

I used the original [test4 scorer](../scripts/v7/analyze_test4.py) with the original lock, result files and altitude traces. Its output matched the archived result JSON byte for byte. I also reran the [geometric failure classifier](../diffdodge/failure_modes.py). This is a reanalysis of recorded PX4 SITL flights in Gazebo. No new test4 flights were flown.

The first pass covered 100 worlds and three arms. If either RGB arm exceeded the 100 ms p95 budget, the pair was repeated once. The oracle used a separate 30 ms budget. There were 24 repeated RGB pairs and 25 repeated oracle attempts, giving **373 records** in total. Two repeated RGB pairs (0054, 0055) and two different oracle runs (0057, 0059) exceeded the budget again. The primary RGB comparison has 98 pairs. The matched three-way subset has 96 worlds.

| Raw outcome ↓ / Calibrated outcome → | Success | Collision | Timeout | Safety abort |
|---|---:|---:|---:|---:|
| Success | 33 | 6 | 2 | 0 |
| Collision | 23 | 18 | 14 | 1 |
| Timeout | 0 | 0 | 1 | 0 |

Of 56 original collisions, **23 became successes** and **14 became timeouts**. Six formerly successful flights collided after calibration. The net difference was 15 successes out of 98 pairs, or +15.3 percentage points (paired Newcombe 95% interval +4.3 to +25.7). The exact one-sided McNemar test uses 23 wins and 8 losses, p = 0.005337. Using first passes only gives 44 versus 29 successes in 100 pairs, p = 0.002962. These are comparisons of depth handling for one trained policy.

| Collision geometry | Raw | Calibrated |
|---|---:|---:|
| Top of obstacle | 20 | 15 |
| Frontal | 16 | 4 |
| Side, seen previously | 8 | 3 |
| Side, previously unseen | 5 | 2 |
| Ground | 7 | 0 |

Top contact accounted for 15 of the 24 remaining collisions. This classification describes impact geometry and does not identify a unique cause. Only 7 of 17 calibrated timeouts ended at or above 2.5 m with horizontal speed below 0.25 m/s. I chose this diagnostic after the study. An endpoint alone cannot show how long the aircraft hovered.

On the 96 common worlds the oracle succeeded 57 times, calibrated RGB 56 and raw RGB 40. A one-world gap is insufficient to establish equivalence. The separately registered test3 comparison of BPTT and PPO remains inconclusive.

[All attempts](../results/replay/flights.jsonl) · [Selections and per-world labels](../results/replay/paired.json) · [Replay logic](../experiments/paired.py)

## 2. Can a smaller policy preserve closed-loop behavior?

The teacher is the frozen v4c32 seed-zero actor. The student processes a 12 × 16 rendered depth grid with three convolutions, embeds 17 state features and predicts bounded acceleration. I compared two ways of collecting training examples.

- **Teacher only** uses states visited by the teacher throughout.
- **Aggregated** starts with the same first batch. The student flies the next two batches and the teacher labels the actions at states the student visits. Each update round retains all earlier examples.

Each run uses the first 576 medium training worlds in three groups of 192. Each group adds 1,200 AdamW updates at learning rate 0.001 with batches of 512. Loss is the mean squared difference in acceleration divided by the respective axis limit before squaring. Episode padding is removed. Policies share initializations by seed, world groups and update budgets. Trajectory lengths and sample counts can differ. I evaluated the final iterate without choosing a checkpoint on the evaluation outcomes.

| Model | Parameters | Successes / 100 dev worlds, seeds 0, 1, 2 | CPU p50 / p95, seed 0 |
|---|---:|---|---:|
| Frozen teacher | 521,283 | 87 (one model) | 194 / 205 µs |
| Teacher only | 65,451 | 82, 83, 85 | 97 / 102 µs |
| Aggregated | 65,451 | 83, 82, 84 | 95 / 101 µs |

Both students cut parameter count by **87.4%**. They also lost two to five successful worlds versus the teacher. Aggregation won by one world at seed 0 and lost by one at seeds 1 and 2. I kept the original flight policy. All six models use the same development worlds, so these are repeated comparisons on 100 environments.

Timing covers eager PyTorch forward calls on an i7-13700H, one CPU thread, batch one. I interleaved models across the same 100 warmup and 1,000 measured inputs. This excludes depth inference, rendering, ROS and PX4. A gain of about 0.1 ms in the actor alone cannot establish a system-wide speedup.

## 3. Extra depth delay

I repeated seed zero with the same point-mass simulator and current state features, delaying only the rendered depth. A FIFO repeats the initial observation during startup. The 15 Hz controller retains its nominal actuator delay in all conditions. This is an exploratory stress test on the same development worlds.

| Extra frames | Teacher | Teacher only | Aggregated |
|---|---:|---:|---:|
| 0 | 87 | 82 | 83 |
| 1 (67 ms) | 81 | 77 | 82 |
| 2 (133 ms) | 74 | 72 | 74 |
| 3 (200 ms) | 60 | 54 | 58 |

The aggregated student's collisions grew from 7 to 24 and timeouts from 10 to 18. This gives a concrete reason to measure observation age alongside inference latency. The simulator uses ideal depth and a 0.10 m camera offset from the teacher configuration. None of the student results measures RGB or physical flight.

[Training and per-world results](../results/replay/distill.json) · [Delay results](../results/replay/stale.json) · [Training code](../experiments/distill.py)

## Replaying on CPU and CUDA

I regenerated all 100 worlds with the public generator and compared the obstacle, start and goal tensors with the archived pool. All matched exactly. Both released seed-zero models reproduced all 200 CUDA outcomes when loaded from NPZ. On CPU, batches of two gave **197/200 matching outcomes**. The teacher-only student completed 83 worlds and the aggregated student completed 84 on CPU. The same three cases still differed when I matched the GPU batch size to the CPU batch size.

| Student | World | CUDA, 100 | CUDA, 2 | CPU, 2 |
|---|---|---|---|---|
| Teacher only | dev_0011 | Collision | Collision | Success |
| Aggregated | dev_0005 | Timeout | Timeout | Success |
| Aggregated | dev_0047 | Timeout | Timeout | Collision |

This is an end-to-end device comparison. Both the renderer and the policy change compute backend. The [diagnostic](../experiments/compare_replay.py) cannot assign the differences to either component alone. I retain the original CUDA counts throughout. The two-world CI smoke check predates the full CPU comparison and does not test device equivalence.

## Reproduce from a clone

Run from the repository root. The paired report only needs NumPy. PyTorch is required for simulation. The two seed-zero students are included as numeric NPZ arrays. The replay regenerates development worlds 200000–200099, runs closed-loop rollouts and lists outcomes that differ from the saved CUDA results. Use the short CPU command first.

~~~sh
python -m pip install numpy
python -m experiments.paired
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m experiments.replay_student --limit 2 --strict
python -m experiments.replay_student --device cpu --jobs 4
python -m experiments.compare_replay
~~~

On a CUDA PyTorch installation the full study can be checked more quickly. The delay command defaults to the two public students. Plotting requires Matplotlib.

~~~sh
python -m experiments.replay_student --device cuda --strict
python -m experiments.stale_depth --out /tmp/students.json
python -m experiments.plot
~~~

To regenerate the compact tables, geometry labels and teacher comparisons from the original experiment directory, use the following commands. DATA points to the data directory and STUDY to the original locked checkout. The original raw logs, lock, teacher, DA2 weights and training pools remain external. The public table supports rescoring from logged outcomes, latency and altitude summaries. Full collision reconstruction still needs the high-rate traces and geometry.

~~~sh
R="$DATA/runs/test4"
python -m diffdodge.failure_modes "$R/main" "$R/rerun_rgb" "$R/rerun_oracle" --pool "$DATA/worlds_t4/test4_pool.pt" --out /tmp/failures.json --md /tmp/failures.md
python -m experiments.paired --extract "$R" "$STUDY/results/LOCK_test4.json" /tmp/failures.json --out /tmp/rescore
python -m experiments.distill --data "$DATA" --out /tmp/students
python -m experiments.stale_depth --teacher "$DATA/ckpt/v4c32_s0" --out /tmp/with-teacher.json
~~~

The distillation command expects the archived training pool with legacy train_0000 style IDs. The stored JSON includes pool hashes and the teacher state hash. The original test4 scorer and flight stack remain unchanged.
