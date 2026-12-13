"""DiffDodge ROS 2 flight node: camera -> depth source -> 16x12 grid -> policy (15 Hz) -> PX4 offboard.

python3 -m diffdodge_ros.node --system {oracle,b1,b2,rgb_clean,rgb_gauss,rgb_bridge,rgb_ppo} --world W.json \
    --policy CKPT_DIR --da2 {DA2.pt|base} --run-dir RUN [--t-max 20] [--cmd-mode acceleration|velocity]

Frames (CONTRACT H1): policy works in ENU (x = course), PX4 in NED; a_ned = (a_y, a_x, -a_z), yaw_ned = pi/2.
Timing (K2): policy timer 15 Hz on sim time, setpoint republished at 30 Hz with zero-order hold (no interpolation).
Watchdog (K13): image age or inference age > --max-age (0.15 s) during the policy phase -> hold position,
safety_abort = true (counted in the denominator by the evaluator).
Outputs RUN/trace.jsonl (50 Hz: t_sim, p_gt, v, a_cmd, img_age, inf_age, mode) and RUN/node_summary.json.
"""
import argparse
import hashlib
import collections
import json
import math
import os
import sys
import threading
import time

import numpy as np
import torch
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from tf2_msgs.msg import TFMessage
from px4_msgs.msg import (OffboardControlMode, TrajectorySetpoint, VehicleCommand, VehicleLocalPosition,
                          VehicleCommandAck, VehicleStatus)

from diffdodge.capture import _decode_image
from diffdodge.depth_proc import depth_proc, dilate_up, obs_to_depth
from diffdodge.evaluate import _goal_time, _obstacle_distance, swept_collision
from diffdodge.frames import enu_ned, enu_yaw_to_ned, local_ned_to_world_enu
from diffdodge.sim import altitude_hold

NAN3 = [math.nan] * 3
YAW_NED = enu_yaw_to_ned(0.0)


def alt_shield(az, z, vz, z_lo, z_hi, kp=4.0, kd=2.5):
    """v3 altitude envelope (ENU, m/s^2): outside [z_lo, z_hi] a PD term bounds the policy's vertical command
    toward the band the training loss already asks for (loss_box z in [0.8, 2.5] m). Inside the band: pass-through."""
    if z < z_lo:
        return max(az, kp * (z_lo - z) - kd * vz)
    if z > z_hi:
        return min(az, kp * (z_hi - z) - kd * vz)
    return az
SYSTEMS = ("oracle", "b1", "b2", "rgb_clean", "rgb_gauss", "rgb_bridge", "rgb_ppo", "oracle_x")  # oracle_x: v8 dev-only second GT-depth label


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def da2_identity(arg):
    if arg in (None, "", "base"):
        return None, "base:" + hashlib.sha256(b"Depth-Anything-V2-Metric-Indoor-Small-hf").hexdigest()[:16]
    return arg, sha_file(arg)


def is_tinygrid(path):
    """v10: a TinyGrid checkpoint sits next to a meta.json with arch == "tinygrid" (diffdodge/tinygrid.py)."""
    if not path:
        return False
    meta = os.path.join(os.path.dirname(path), "meta.json")
    return os.path.exists(meta) and json.load(open(meta)).get("arch") == "tinygrid"


class DodgeNode(Node):
    def __init__(self, a, world):
        # D2 smoke6: use_sim_time made rclpy run a Python /clock callback at 250 Hz (plus gt 83, lpos 54, camera 30 Hz),
        # starving the executor (0.1-0.2 s wall stalls -> watchdog). Sim time is now estimated from message stamps
        # (gt pose, images) extrapolated with the monotonic clock; all timers run on the steady clock.
        super().__init__("dd_node")
        self._clk = None          # (latest sim stamp seen, monotonic time it was seen)
        self._now_last = 0.0
        self.a, self.world = a, world
        self.ns, self.sysid = a.ns, a.sysid
        self.dev = os.environ.get("DD_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")   # DA2
        # D2 smoke8: a CUDA sync holds the GIL; on a GPU shared with Gazebo rendering it stalled the executor
        # 0.1-0.3 s. The small policy + depth_proc run on CPU; DA2 stays on GPU and is awaited by event polling.
        self.pdev = a.policy_device
        torch.set_num_threads(2)
        self.lock = threading.RLock()
        self.wall_clock = Clock(clock_type=ClockType.SYSTEM_TIME)
        self.steady_clock = Clock(clock_type=ClockType.STEADY_TIME)
        # ---- policy / depth source
        self.policy_sha, self.da2_sha = None, None
        self.a_max, self.a_max_z = 6.0, 3.0
        self.planar = None   # v6: (kp, kd) of the PD altitude hold when the checkpoint was trained with SimCfg.planar
        self.stack = (1, 1)  # v7: (k, stride) frame stack from policy.json
        if a.system in ("b1", "b2"):
            from diffdodge.baseline import BASELINES
            self.pf = BASELINES[a.system][1]()
            self.policy_sha = BASELINES[a.system][0]
        else:
            from diffdodge.policy import Actor
            meta = json.load(open(os.path.join(a.policy, "policy.json")))
            from diffdodge.train_bptt import sha256_state
            self.a_max, self.a_max_z = map(float, meta["a_max"])
            if not math.isclose(float(meta["dt"]), 1 / 15):
                raise ValueError("Expected a 15 Hz policy checkpoint")
            weights = torch.load(os.path.join(a.policy, "best.pt"), map_location="cpu")
            self.policy_sha = sha256_state(weights)
            if self.policy_sha != meta["sha256"]:
                raise ValueError("best.pt does not match policy.json sha256")
            fs = meta.get("frame_stack") or {}
            self.stack = (int(fs.get("k", 1)), int(fs.get("stride", 1)))
            self.grid_hist = collections.deque(maxlen=(self.stack[0] - 1) * self.stack[1] + 1)
            self.policy = Actor(a_max_xy=self.a_max, a_max_z=self.a_max_z, in_ch=self.stack[0])
            self.policy.load_state_dict(weights)
            self.policy.to(self.pdev).eval()
            sc = meta.get("sim_cfg") or {}
            if sc.get("planar"):
                self.planar = (float(sc["z_kp"]), float(sc["z_kd"]))
        self.use_rgb = a.system.startswith("rgb")
        self.conformal = None
        if a.depth_conformal:   # v10: "FILE:ALPHA" from scripts/v7/conformal_depth.py
            path, alpha = a.depth_conformal.rsplit(":", 1)
            cal = json.load(open(path))
            q = torch.tensor(cal[alpha], dtype=torch.float32)
            if bool((q[1:] > q[:-1] + 1e-9).any()) or bool((q < 1).any()):
                raise ValueError("conformal margins must be >= 1 and non-increasing in depth")
            self.conformal = (torch.tensor(cal["bins"], dtype=torch.float32), q)
        if self.use_rgb:
            da2_path, self.da2_sha = da2_identity(a.da2)
            self.tinygrid = is_tinygrid(da2_path)   # v10: --da2 may name a TinyGrid checkpoint (same depth interface)
            if self.tinygrid:
                from diffdodge.tinygrid import load as load_tinygrid
                self.da2 = load_tinygrid(da2_path, self.dev)
            else:
                from diffdodge.da2.infer import load_model
                self.da2 = load_model(da2_path, self.dev)
        self._warmup()
        # ---- v5 runtime CBF safety filter (dev only; off unless --cbf / DD_CBF is set)
        self.cbf, self.gt_hist = None, []
        from diffdodge_ros.safety import CbfFilter, parse_cfg
        cbf_cfg = parse_cfg(a.cbf)
        if cbf_cfg is not None:
            unknown = set(cbf_cfg) - set(CbfFilter.KEYS)
            if unknown:
                raise ValueError(f"unknown --cbf keys {sorted(unknown)}")
            self.cbf = CbfFilter(**cbf_cfg, a_max=self.a_max, a_max_z=self.a_max_z)
        # ---- ROS I/O
        q_px4 = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                           history=HistoryPolicy.KEEP_LAST, depth=1)
        q_sens = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1)
        self.p_mode = self.create_publisher(OffboardControlMode, self.ns + "/fmu/in/offboard_control_mode", q_px4)
        self.p_traj = self.create_publisher(TrajectorySetpoint, self.ns + "/fmu/in/trajectory_setpoint", q_px4)
        self.p_cmd = self.create_publisher(VehicleCommand, self.ns + "/fmu/in/vehicle_command", q_px4)
        cb_io = MutuallyExclusiveCallbackGroup()
        cb_img = MutuallyExclusiveCallbackGroup()   # image decode must not delay lpos/gt
        self.create_subscription(VehicleStatus, self.ns + "/fmu/out/vehicle_status", self._st, q_px4, callback_group=cb_io)
        self.create_subscription(VehicleStatus, self.ns + "/fmu/out/vehicle_status_v1", self._st, q_px4, callback_group=cb_io)
        self.create_subscription(VehicleLocalPosition, self.ns + "/fmu/out/vehicle_local_position", self._lp, q_px4,
                                 callback_group=cb_io)
        self.create_subscription(VehicleCommandAck, self.ns + "/fmu/out/vehicle_command_ack", self._ack,
                                 q_px4, callback_group=cb_io)
        self.depth_aux = None
        self.depth_buf = collections.deque(maxlen=8)   # v7: exact-stamp GT depth for in-flight DA2 training pairs
        # v7 DA2-DAgger: DD_SAVE_PAIRS=DIR saves (RGB, GT depth) with the SAME stamp at approach frames (needs --pair-depth)
        self.save_dir = os.environ.get("DD_SAVE_PAIRS") if (self.use_rgb and a.pair_depth) else None
        self.n_saved, self.save_q = 0, None
        if self.save_dir:
            import queue
            self.save_q = queue.Queue(maxsize=64)
            self.save_wid = os.path.splitext(os.path.basename(a.world))[0]
            threading.Thread(target=self._save_loop, daemon=True).start()
        if self.use_rgb:
            self.create_subscription(Image, "/dd/rgbd/image", self._image, q_sens, callback_group=cb_img)
            if a.pair_depth:   # diagnostic: GT depth alongside DA2, logged per inference (in-flight error parity)
                self.create_subscription(Image, "/dd/rgbd/depth_image", self._depth_pair, q_sens, callback_group=cb_img)
        else:
            self.create_subscription(Image, "/dd/rgbd/depth_image", self._image, q_sens, callback_group=cb_img)
        self.create_subscription(TFMessage, "/dd/gt_pose", self._gt, q_sens, callback_group=cb_io)
        # ---- state
        self.status = self.lpos = None
        self.image = self.gt = None
        self.lp_at = None
        self.acks = []
        self.last_trace = self.last_policy_gt = None
        self.pending = None
        self.stop_stream = False
        self.phase = "wait_ekf"
        self.sp = dict(kind="pos", pos=None, acc=[0.0, 0.0, 0.0])
        self.a_cmd_enu = np.zeros(3)
        self.last_act = torch.zeros(1, 3, 3, device=self.pdev)
        self.inf_stamp = None                 # sim time of the image used by the latest inference
        self.inf_done_sim = None
        self.vel_ned = None
        self.t0_sim = None
        self.end_sim = None
        self.safety_abort = False
        self.end_wall = None
        self.land_sent = False
        self.in_goal_since = None
        self.lat, self.n_img, self.n_pol, self.n_pub = [], 0, 0, 0
        self.skips = {}
        self.io_log = open(os.path.join(a.run_dir, "policy_io.jsonl"), "w") if a.log_io else None
        self.trace = open(os.path.join(a.run_dir, "trace.jsonl"), "w")
        os.makedirs(os.path.join(a.run_dir, "live"), exist_ok=True)
        self.spawn = (*world["start"][:2], 0.0)  # world ENU of the EKF reference point (on the ground at start)
        # D2 smoke5: the EKF is still converging when the node starts (vz ~ -0.8 m/s at rest) and its z drifts
        # 0.2-0.9 m from truth. Wait until it settles on the ground and take that NED point as the reference.
        self.ned_ref, self.t_settle, self.settle_buf, self.t_wait0, self.z_off = None, None, [], None, None
        self.alt = world["start"][2] if a.alt is None else a.alt
        self.goal = np.array(world["goal"], dtype=float)
        self.t_start_wall = time.monotonic()
        self.done = False
        cb_pol, cb_pub = MutuallyExclusiveCallbackGroup(), MutuallyExclusiveCallbackGroup()
        # D2: poll at 60 Hz and run the policy as soon as a new frame >= one policy period newer than the last
        # inferred frame exists (15 Hz decimation on image stamps), then publish immediately (no 30 Hz wait).
        # D2 smoke9: the policy runs on its own thread (not an executor callback); the rclpy MultiThreadedExecutor
        # busy-waits on ready timers of a busy group and starved the other callbacks (0.1-0.18 s stalls).
        self.pol_thread = threading.Thread(target=self._policy_loop, daemon=True)
        self.pol_thread.start()
        self.create_timer(1 / 30, self._pub_tick, callback_group=cb_pub, clock=self.steady_clock)
        self.create_timer(1 / 50, self._trace_tick, callback_group=cb_pub, clock=self.steady_clock)
        self.create_timer(0.1, self._fsm_tick, callback_group=cb_pub, clock=self.steady_clock)
        self.create_timer(0.1, self._wall_tick, callback_group=cb_pub, clock=self.steady_clock)
        self._tick_mono, self.n_stalls = time.monotonic(), 0
        threading.Thread(target=self._stall_watch, daemon=True).start()

    # ------------------------------------------------------------------ callbacks
    def _st(self, m):
        with self.lock:
            self.status = m

    def _lp(self, m):
        with self.lock:
            self.lpos, self.lp_at = m, self.now()

    def _ack(self, m):
        with self.lock:
            self.acks.append(dict(t_sim=self.now(), command=int(m.command), result=int(m.result)))

    @staticmethod
    def _stamp(msg):
        return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def _image(self, m):
        received = time.monotonic()
        try:
            image = _decode_image(m, depth=not self.use_rgb)
        except ValueError as error:
            self.get_logger().warning(str(error), throttle_duration_sec=2.0)
            return
        stamp = self._stamp(m)
        with self.lock:
            if stamp <= 0 or (self.image is not None and stamp <= self.image[1]):
                return
            self.image = image, stamp, received
            self._anchor(stamp)
            if self.phase == "policy":
                self.n_img += 1

    def _depth_pair(self, m):
        try:
            d = _decode_image(m, depth=True)
        except ValueError:
            return
        with self.lock:
            self.depth_aux = d, self._stamp(m)
            self.depth_buf.append(self.depth_aux)

    def _save_loop(self):
        from PIL import Image as PILImage
        while True:
            k, rgb, depth = self.save_q.get()
            out = os.path.join(self.save_dir, self.save_wid, f"{k:05d}")
            os.makedirs(out, exist_ok=True)
            PILImage.fromarray(rgb).save(os.path.join(out, "rgb.png"))
            np.save(os.path.join(out, "depth.npy"), depth.astype(np.float16))

    def _maybe_save_pair(self, img, stamp, n_pol, every=2, near_m=3.0):
        if self.save_q is None or n_pol % every:
            return
        with self.lock:
            match = [d for d, st in self.depth_buf if abs(st - stamp) < 0.004]
        if not match:
            return self._skip("pair_no_exact_stamp")
        d = match[0]
        h, w = d.shape[:2]
        c = d[h // 4: 3 * h // 4, w // 8: 7 * w // 8]
        c = c[np.isfinite(c) & (c > 0.05)]
        if c.size == 0 or float(c.min()) > near_m:
            return
        try:
            self.save_q.put_nowait((n_pol, img.copy(), np.asarray(d, np.float32).copy()))
            self.n_saved += 1
        except Exception:
            self._skip("pair_queue_full")

    def _gt(self, m):
        for tf in m.transforms:
            if tf.child_frame_id == self.a.gt_frame:
                t, q = tf.transform.translation, tf.transform.rotation
                xyz, stamp = (t.x, t.y, t.z), self._stamp(tf)
                with self.lock:
                    if stamp > 0 and np.isfinite(xyz).all() and (self.gt is None or stamp > self.gt[1]):
                        self.gt = xyz, stamp
                        if self.cbf is not None:
                            self.gt_hist.append((stamp, xyz, (q.x, q.y, q.z, q.w)))
                            del self.gt_hist[:-64]
                        self._anchor(stamp)
                return

    def _anchor(self, stamp):
        """Called with self.lock held: a message stamped `stamp` (sim time) has just arrived."""
        if self._clk is None or stamp > self._clk[0]:
            self._clk = stamp, time.monotonic()

    def now(self):
        """Sim-time estimate (s): newest message stamp + wall time elapsed since it arrived (RTF ~ 1 in our SITL).
        Monotonic; keeps advancing if the simulator freezes, so the watchdog still fires."""
        with self.lock:
            if self._clk is None:
                return 0.0
            t = self._clk[0] + (time.monotonic() - self._clk[1])
            self._now_last = max(self._now_last, t)
            return self._now_last

    # ------------------------------------------------------------------ PX4 helpers
    def now_us(self):
        return self.wall_clock.now().nanoseconds // 1000

    def cmd(self, command, p1=0.0, p2=0.0):
        m = VehicleCommand()
        m.timestamp = self.now_us()
        m.command, m.param1, m.param2 = command, float(p1), float(p2)
        m.target_system, m.target_component, m.source_system, m.source_component = self.sysid, 1, 1, 1
        m.from_external = True
        self.p_cmd.publish(m)

    def _age(self, now, stamp):
        if stamp is None or stamp - now > self.a.max_age:
            return math.inf
        return max(0.0, now - stamp)

    def _position_valid(self, now):
        lp = self.lpos
        return (lp is not None and self._age(now, self.lp_at) <= self.a.max_age
                and lp.xy_valid and lp.z_valid and np.isfinite((lp.x, lp.y, lp.z)).all())

    def _ekf_valid(self, now):
        lp = self.lpos
        return (self._position_valid(now) and lp.v_xy_valid and lp.v_z_valid
                and np.isfinite((lp.vx, lp.vy, lp.vz)).all())

    def _pub_tick(self):
        now = self.now()
        with self.lock:
            received = None
            if self.phase in ("ready_policy", "policy"):
                received = self._select_command(now)
            if not self.stop_stream:
                self._publish()
                if received is not None:
                    self.lat.append((time.monotonic() - received) * 1000)

    def _select_command(self, now):
        src_age = self._age(now, self.image[1] if self.image is not None else None)
        if not self._ekf_valid(now) or not self._offboard():
            self._finish("offboard_or_ekf_lost", safety=True)
            return
        if self.gt is None or self._age(now, self.gt[1]) > self.a.gt_max_age:
            self._finish("gt_stale", infra=True)   # evaluation-only signal: looser than the control watchdog
            return
        if self.phase == "policy" and now >= self.t0_sim + self.a.t_max:
            self._hold(now)
            return  # trace tick completes the mission on the deadline sample
        if self.pending is not None and src_age <= self.a.max_age:
            a_raw, a_cmd, v_sp, stamp, inferred, received = self.pending
            self.pending = None
            if max(self._age(now, stamp), self._age(now, inferred)) <= self.a.max_age:
                if self.phase == "ready_policy":
                    self.phase, self.t0_sim = "policy", now
                self.last_act = torch.cat([self.last_act[:, 1:], a_raw[:, None]], 1)
                self.sp.update(kind="acc", acc=enu_ned(a_cmd))
                self.vel_ned = v_sp
                self.a_cmd_enu, self.inf_stamp, self.inf_done_sim = a_cmd, stamp, inferred
                self.n_pol += 1
                return received
        if self.phase == "ready_policy" and now - self.t_phase <= self.a.first_action_grace:
            return  # continue the takeoff hold while the first result is prepared
        # liveness (K13): camera still streaming and inference still producing. The image age of the held
        # command is checked once when it is accepted above; ZOH holds it for up to one policy period by design.
        if max(src_age, self._age(now, self.inf_done_sim)) > self.a.max_age:
            self._finish("watchdog", safety=True)

    def _publish(self):
        if self.sp["pos"] is None and self.sp["kind"] == "pos":
            return
        m = OffboardControlMode()
        m.timestamp = self.now_us()
        s = TrajectorySetpoint()
        s.timestamp = m.timestamp
        s.yaw = YAW_NED
        if self.sp["kind"] == "pos":
            m.position = True
            s.position = [float(v) for v in self.sp["pos"]]
            s.velocity, s.acceleration = NAN3, NAN3
        else:
            acc = self.sp["acc"]
            if self.planar is not None and self.gt is not None and self.lpos is not None:
                # v6: same PD altitude hold as the sim (SimCfg.planar), at the 30 Hz publish rate; the policy's az is unused
                az = altitude_hold(float(self.goal[2]), float(self.gt[0][2]), -float(self.lpos.vz), *self.planar, self.a_max_z)
                acc = (acc[0], acc[1], -az)
            if self.a.cmd_mode == "acceleration":
                m.acceleration = True
                s.position, s.velocity = NAN3, NAN3
                s.acceleration = [float(v) for v in acc]
            else:   # K5(b): velocity + acceleration feed-forward
                m.velocity = True
                s.position = NAN3
                s.velocity = list(self.vel_ned)
                s.acceleration = [float(v) for v in acc]
            if self.phase == "policy":
                self.n_pub += 1
        self.p_mode.publish(m)
        self.p_traj.publish(s)

    # ------------------------------------------------------------------ state in ENU
    def ekf_enu(self, lp):
        r = self.ned_ref or (0.0, 0.0, 0.0)
        p = local_ned_to_world_enu((lp.x - r[0], lp.y - r[1], lp.z - r[2]), self.spawn)
        return np.asarray(p), np.asarray(enu_ned((lp.vx, lp.vy, lp.vz)))

    def state_vec(self, lp, last_act, gt=None):
        p, v = self.ekf_enu(lp)
        if self.a.pos_source == "gt" and gt is not None:
            # D2 smoke7: the SITL EKF height drifts ~1 m within a flight (baro), the sim state is exact.
            # Position comes from the Gazebo pose (treated as an indoor mocap system); velocity stays EKF.
            p = np.asarray(gt[0], dtype=float)
        to_goal = self.goal - p
        dist = np.linalg.norm(to_goal)
        gd = to_goal / max(dist, 1e-6)
        s = np.concatenate([v, gd, [min(dist, 10) / 10], [p[2]]])
        return torch.cat([torch.tensor(s, dtype=torch.float32, device=self.pdev)[None],
                          last_act.reshape(1, -1) / self.a_max], -1)

    # ------------------------------------------------------------------ policy (15 Hz)
    @torch.no_grad()
    def _warmup(self, n=5):
        """First CUDA calls (cuDNN init, kernel selection) take >150 ms; do them before the policy phase."""
        dummy_state = torch.zeros(1, 17, device=self.pdev)
        for _ in range(n):
            if self.use_rgb:
                d = self._da2(np.zeros((240, 320, 3), np.uint8))
            else:
                d = torch.full((1, 240, 320), 5.0)
            g = depth_proc(d, pool=20)
            if self.a.system not in ("b1", "b2"):
                self.policy(g.repeat(1, self.policy.in_ch, 1, 1), dummy_state)
        if self.use_rgb and str(self.dev).startswith("cuda"):
            torch.cuda.synchronize()

    def _da2(self, img):
        """DA2 on self.dev -> metric depth [1,240,320] on CPU. Waits for the GPU by polling a CUDA event with
        sleeps (releases the GIL) instead of a blocking sync inside .cpu()."""
        if self.tinygrid:
            from diffdodge.tinygrid import predict_depth as predict
        else:
            from diffdodge.da2.infer import predict
        d = predict(self.da2, img, self.dev)
        if str(self.dev).startswith("cuda"):
            ev = torch.cuda.Event()
            ev.record()
            while not ev.query():
                time.sleep(0.0005)
        return d.cpu()

    def _skip(self, why):
        self.skips[why] = self.skips.get(why, 0) + 1

    def _policy_loop(self, hz=120.0):
        while not self.done:
            t = time.monotonic()
            try:
                self._policy_tick()
            except Exception as e:   # never die silently: the liveness watchdog would then abort the flight
                self.get_logger().error(f"policy tick failed: {e!r}", throttle_duration_sec=1.0)
            time.sleep(max(0.0, t + 1 / hz - time.monotonic()))

    @torch.no_grad()
    def _pair_fields(self, grid, stamp):
        """Called with self.lock held. With --pair-depth: min-pooled metres (make_labels convention) for DA2 and GT."""
        if not (self.use_rgb and self.a.pair_depth and self.depth_aux is not None):
            return {}
        d, st = self.depth_aux
        gt = obs_to_depth(depth_proc(torch.from_numpy(d.astype(np.float32, copy=True))[None], pool=20))
        return dict(da2_m=[round(float(x), 3) for x in obs_to_depth(grid).flatten().tolist()],
                    gt_m=[round(float(x), 3) for x in gt.flatten().tolist()], gt_stamp=round(st, 4),
                    pair_dt=round(stamp - st, 4))

    def _policy_tick(self):
        with self.lock:
            if self.phase not in ("ready_policy", "policy"):
                return
            if self.pending is not None:
                return self._skip("pending")
            now = self.now()
            src, lp, last_act, gt = self.image, self.lpos, self.last_act, self.gt
            if src is None:
                return self._skip("no_image")
            if not self._ekf_valid(now):
                return self._skip("ekf_invalid_or_stale")
            img, stamp, t_recv = src
            if self._age(now, stamp) > self.a.max_age:
                return self._skip("image_stale")
            if self.inf_stamp is not None and stamp < self.inf_stamp + 1 / 15 - 0.01:
                return  # 15 Hz decimation on image time (not a skip)
        if self.use_rgb:
            self._maybe_save_pair(img, stamp, self.n_pol)
            d = self._da2(img.copy())
        else:
            d = torch.from_numpy(img.astype(np.float32, copy=True))[None]
        if self.a.depth_xform != (1.0, 0.0):   # v8 dev-only: policy sees a*d - delta (obstacles nearer)
            d = self.a.depth_xform[0] * d - self.a.depth_xform[1]
        if self.conformal is not None:   # v10 dev-only: d / q(d), per-bin conformal margin (non-increasing q)
            edges, q = self.conformal
            d = d / q[torch.bucketize(d, edges, right=True).clamp(1, len(q)) - 1]
        grid = depth_proc(d, pool=20)
        if self.use_rgb and self.a.dilate_up > 0:
            grid = dilate_up(grid, self.a.dilate_up)
        state = self.state_vec(lp, last_act, gt)
        if self.a.system in ("b1", "b2"):
            a = self.pf.act(grid.cpu(), state.cpu()).to(self.pdev)
        elif self.stack[0] > 1:   # v7 frame stack: [now, now - stride, ...] over policy ticks, oldest repeated at start
            self.grid_hist.append(grid)
            h = list(self.grid_hist)
            k, s = self.stack
            a = self.policy(torch.cat([h[max(len(h) - 1 - j * s, 0)] for j in range(k)], 1), state)
        else:
            a = self.policy(grid, state)
        a_np = a[0].detach().cpu().numpy().astype(float)
        if not np.isfinite(a_np).all():
            return  # the publish watchdog will select hold
        a_np[:2] *= self.a_max / max(np.linalg.norm(a_np[:2]), self.a_max)
        if self.a.alt_shield and self.a.system not in ("b1", "b2"):
            a_np[2] = alt_shield(a_np[2], float(state[0, 7]), float(state[0, 2]), *self.a.alt_shield)
        a_np[2] = np.clip(a_np[2], -self.a_max_z, self.a_max_z)
        cbf_info = {}
        if self.cbf is not None:
            a_np, cbf_info = self._cbf_step(d, stamp, lp, a_np)
        v_ned = np.asarray((lp.vx, lp.vy, lp.vz)) + np.asarray(enu_ned(a_np)) / 15
        with self.lock:
            inferred = self.now()
            if self.phase not in ("ready_policy", "policy") or self._age(inferred, stamp) > self.a.max_age:
                return
            self.pending = a, a_np, v_ned, stamp, inferred, t_recv
            if self.io_log is not None:
                self.io_log.write(json.dumps(dict(t=round(inferred, 4), stamp=round(stamp, 4), grid=[round(float(x), 3) for x in grid.flatten().tolist()],
                                                  state=[round(float(x), 4) for x in state.flatten().tolist()],
                                                  a_raw=[round(float(x), 3) for x in a.flatten().tolist()],
                                                  **({} if not cbf_info else dict(
                                                      a_cbf=[round(float(x), 3) for x in a_np.tolist()],
                                                      cbf_h=round(cbf_info["h_min"], 3) if math.isfinite(cbf_info["h_min"]) else None,
                                                      cbf_dev=round(cbf_info["dev"], 3), cbf_pts=cbf_info["n_pts"],
                                                      cbf_near=cbf_info["near"])),
                                                  **self._pair_fields(grid, stamp))) + "\n")
            received = self._select_command(inferred) if self.phase in ("ready_policy", "policy") else None
            if received is not None and not self.stop_stream:
                self._publish()
                self.lat.append((time.monotonic() - received) * 1000)
            n_pol = self.n_pol
        if n_pol % 8 == 0:
            try:
                json.dump(dict(grid=grid[0, 0].cpu().tolist(), a=a_np.tolist(), t=self.now()),
                          open(os.path.join(self.a.run_dir, "live", "grid.json"), "w"))
            except OSError:
                pass

    def _cbf_step(self, d, stamp, lp, a_np):
        """Add this frame's depth to the point memory (pose = Gazebo sample nearest the image stamp), then filter."""
        from diffdodge_ros.safety import quat_to_rot
        with self.lock:
            hist = list(self.gt_hist)
        if not hist:
            return a_np, {}
        st, xyz, q = min(hist, key=lambda h: abs(h[0] - stamp))
        depth = d[0].numpy() if torch.is_tensor(d) else np.asarray(d)[0]
        self.cbf.add(depth, stamp, xyz, quat_to_rot(*q))
        _, v = self.ekf_enu(lp)
        p_now = np.asarray(hist[-1][1], float)
        return self.cbf(a_np, p_now, v)

    # ------------------------------------------------------------------ trace (50 Hz)
    def _stall_watch(self):
        """Diagnostics: if the 50 Hz trace timer has not started for > 80 ms, dump every thread's stack once."""
        import sys, traceback
        dumped = False
        while not self.done:
            time.sleep(0.01)
            late = time.monotonic() - self._tick_mono
            if late > 0.08 and not dumped and self.phase in ("ready_policy", "policy") and self.n_stalls < 30:
                dumped = True
                self.n_stalls += 1
                with open(os.path.join(self.a.run_dir, "stalls.log"), "a") as f:
                    f.write(f"=== stall {self.n_stalls} late {late:.3f}s at mono {time.monotonic():.3f}\n")
                    for tid, fr in sys._current_frames().items():
                        if tid != threading.get_ident():
                            f.write(f"--- thread {tid}\n" + "".join(traceback.format_stack(fr, limit=8)))
            elif late < 0.03:
                dumped = False

    def _trace_tick(self):
        self._tick_mono = time.monotonic()
        with self.lock:
            if self.end_wall is not None or self.gt is None or self.lpos is None:
                return
            p_gt, stamp = self.gt
            previous = self.last_trace
            if previous is not None and stamp <= previous[0]:
                return
            _, v = self.ekf_enu(self.lpos)
            now = self.now()
            age = self._age(now, self.image[1] if self.image else None)
            inf_age = self._age(now, self.inf_done_sim)
            self.trace.write(json.dumps(dict(t_sim=stamp, t_now=round(now, 4), wall=round(time.monotonic(), 4), p_gt=p_gt, v=v.tolist() if np.isfinite(v).all() else None,
                                             a_cmd=self.a_cmd_enu.tolist(),
                                             img_age=age if math.isfinite(age) else None,
                                             inf_age=inf_age if math.isfinite(inf_age) else None,
                                             mode=self.phase), allow_nan=False) + "\n")
            self.last_trace = stamp, p_gt
            if self.phase == "policy" and stamp >= self.t0_sim:
                if self.last_policy_gt is None:
                    start = np.asarray(p_gt)
                    if previous is not None and previous[0] < self.t0_sim:
                        start = np.asarray(previous[1])
                        start += (self.t0_sim - previous[0]) / (stamp - previous[0]) * (p_gt - start)
                    self.last_policy_gt = self.t0_sim, start
                if stamp > self.t0_sim:
                    self._check_outcome(stamp, p_gt)

    def _check_outcome(self, stamp, p_gt):
        t0, p0 = self.last_policy_gt
        end = self.t0_sim + self.a.t_max
        p0, p1 = np.asarray(p0), np.asarray(p_gt)
        if stamp > end:
            p1 = p0 + (end - t0) / (stamp - t0) * (p1 - p0)
        t1 = min(stamp, end)
        segment = np.stack((p0, p1))
        # A signed distance can decrease by at most the length of the segment.
        reach = 0.30 + np.linalg.norm(p1 - p0) + 1e-10
        nearby = [ob for ob in self.world["obstacles"] if _obstacle_distance(p0[None], ob)[0] <= reach]
        hit, fraction, _ = swept_collision(segment, {"obstacles": nearby})
        collision = t0 + fraction * (t1 - t0) if hit else math.inf
        reached = math.inf
        if self.in_goal_since is None:
            enter = _goal_time((t0, t1), segment, self.goal, 1.0, 0.0, t1)
            self.in_goal_since = enter if math.isfinite(enter) else None
        if self.in_goal_since is not None:
            if np.linalg.norm(p1 - self.goal) <= 1.0 and t1 >= self.in_goal_since + 0.3:
                reached = self.in_goal_since + 0.3
            elif np.linalg.norm(p1 - self.goal) > 1.0:
                # Reverse the same segment to obtain the time of exit.
                enter_back = _goal_time((-t1, -t0), segment[::-1], self.goal, 1.0, 0.0, -t0)
                if math.isfinite(enter_back) and -enter_back >= self.in_goal_since + 0.3:
                    reached = self.in_goal_since + 0.3
                self.in_goal_since = None
        self.last_policy_gt = t1, p1
        if hit and collision <= reached + 1e-10:
            self._finish("collision", end_sim=collision)
        elif math.isfinite(reached):
            self._finish("goal", end_sim=reached)
        elif stamp >= end:
            self._finish("t_max", end_sim=end)

    def _offboard(self):
        st = self.status
        return st is not None and st.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD

    def _hold(self, now, force=False):
        if self._position_valid(now):
            lp = self.lpos
            if force or self.sp["kind"] != "pos" or self.sp["pos"] is None:
                self.sp.update(kind="pos", pos=(lp.x, lp.y, lp.z))
        else:
            self.stop_stream = True
        self.a_cmd_enu = np.zeros(3)

    # ------------------------------------------------------------------ mission FSM (10 Hz)
    def _alt_now(self):
        """Altitude above ground: Gazebo pose (mocap) when --pos-source gt, else EKF relative to ned_ref."""
        if self.a.pos_source == "gt" and self.gt is not None:
            return float(self.gt[0][2])
        return float(self.ned_ref[2] - self.lpos.z)

    def _takeoff_z(self):
        """NED z setpoint for the takeoff altitude. With mocap the EKF->world z offset is tracked (EMA) so the
        EKF height drift does not change the real takeoff altitude."""
        if self.a.pos_source == "gt" and self.gt is not None and self.lpos is not None:
            off = self.lpos.z + self.gt[0][2]          # EKF NED z of the ground plane
            self.z_off = off if self.z_off is None else 0.8 * self.z_off + 0.2 * off
            return self.z_off - self.alt
        return self.ned_ref[2] - self.alt

    def _fsm_tick(self):
        now = self.now()
        with self.lock:
            lp, st = self.lpos, self.status
            if self.phase == "wait_ekf":
                if self._ekf_valid(now) and st is not None and self.gt is not None:
                    still = math.hypot(lp.vx, lp.vy) < 0.1 and abs(lp.vz) < 0.1
                    self.t_settle = (self.t_settle or now) if still else None
                    self.settle_buf = (self.settle_buf + [(lp.x, lp.y, lp.z)])[-10:] if still else []
                    if self.t_wait0 is None:
                        self.t_wait0 = now
                    waited = now - self.t_wait0
                    if (self.t_settle is not None and now - self.t_settle >= self.a.ekf_settle) or waited > 40.0:
                        if waited > 40.0 and not self.settle_buf:
                            self.get_logger().warning("EKF did not settle in 40 s; using current position as reference")
                            self.settle_buf = [(lp.x, lp.y, lp.z)]
                        self.ned_ref = tuple(float(v) for v in np.mean(self.settle_buf, 0))
                        self.sp.update(kind="pos", pos=(lp.x, lp.y, self._takeoff_z()))
                        self.phase, self.t_phase = "prestream", now
            elif self.phase == "prestream" and now - self.t_phase >= 1.5:
                self.cmd(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1, 6)
                self.phase, self.t_phase = "takeoff", now
                self.t_request = now
                self.t_stable = None
            elif self.phase == "takeoff":
                self.sp["pos"] = (self.sp["pos"][0], self.sp["pos"][1], self._takeoff_z())
                armed = st.arming_state == VehicleStatus.ARMING_STATE_ARMED
                if now - self.t_request >= 1.0:
                    if not self._offboard():
                        self.cmd(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1, 6)
                    elif not armed:
                        self.cmd(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1)
                    self.t_request = now
                stable = (self._ekf_valid(now) and armed and self._offboard() and abs(self._alt_now() - self.alt) < 0.15
                          and math.hypot(lp.vx, lp.vy) < 0.2 and abs(lp.vz) < 0.2)
                if not stable:
                    self.t_stable = None
                elif self.t_stable is None:
                    self.t_stable = now
                elif now - self.t_stable >= 2.0 and self.image is not None:
                    self.phase, self.t_phase = "ready_policy", now
                if now - self.t_phase > 25.0:
                    self._finish("takeoff_or_camera_timeout", infra=True)

    def _wall_tick(self):
        now = time.monotonic()
        with self.lock:
            if self.end_wall is None:
                if now - self.t_start_wall >= self.a.wall_timeout:
                    self._finish("wall_timeout", infra=True)
                    self.stop_stream = True
                return
            if self.safety_abort or self.end_code != 0:
                if now - self.end_wall >= 1.0:
                    self.done = True
                return
            if now - self.end_wall >= 1.0 and not self.land_sent:
                self.cmd(VehicleCommand.VEHICLE_CMD_NAV_LAND)
                self.land_sent = True
                self.stop_stream = True
            if self.land_sent and self.status.arming_state != VehicleStatus.ARMING_STATE_ARMED:
                self.done = True
            if now - self.end_wall >= 15.0:
                self.done = True
                if self.status.arming_state == VehicleStatus.ARMING_STATE_ARMED:
                    self.get_logger().warning("Disarm was not confirmed after NAV_LAND")

    def _finish(self, reason, safety=False, infra=False, end_sim=None):
        if self.end_wall is not None:
            return
        now = self.now()
        self._hold(now, force=self.phase == "ready_policy")
        if not self._offboard():
            self.stop_stream = True
        self.end_wall = time.monotonic()
        self.safety_abort = safety
        self.end_sim = now if end_sim is None else end_sim
        self.end_reason = reason
        self.end_code = 3 if infra else 0
        self.phase_at_end, self.phase = self.phase, "hold"
        self.pending = None
        self.trace.flush()

    def write_summary(self):
        with self.lock:
            dur = max((self.end_sim or 0) - (self.t0_sim or 0), 1e-6)
            p50, p95 = np.percentile(self.lat, (50, 95)) if self.lat else (0.0, 0.0)
            summary = dict(policy_sha=self.policy_sha, da2_sha=self.da2_sha, cmd_mode=self.a.cmd_mode,
                           lat_p50=float(p50), lat_p95=float(p95), n_latency_samples=len(self.lat),
                           latency_ms=self.lat,
                           hz=dict(img=self.n_img / dur, policy=self.n_pol / dur, pub=self.n_pub / dur), skips=dict(self.skips),
                           safety_abort=self.safety_abort, t0_sim=self.t0_sim, end_reason=self.end_reason,
                           system=self.a.system, phase_at_end=self.phase_at_end, n_pairs_saved=self.n_saved,
                           acks=self.acks, land_sent=self.land_sent, ned_ref=self.ned_ref,
                           pos_source=self.a.pos_source, n_stalls=self.n_stalls,
                           cbf=None if self.cbf is None else self.cbf.summary(), planar=self.planar)
            with open(os.path.join(self.a.run_dir, "node_summary.json"), "w") as stream:
                json.dump(summary, stream, indent=1, allow_nan=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True, choices=SYSTEMS)
    ap.add_argument("--world", required=True)
    ap.add_argument("--policy", default=None)
    ap.add_argument("--da2", default="base")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--t-max", type=float, default=20.0)
    ap.add_argument("--cmd-mode", default="acceleration", choices=["acceleration", "velocity"])
    ap.add_argument("--ns", default="/px4_8")
    ap.add_argument("--sysid", type=int, default=9)
    ap.add_argument("--alt", type=float, help="override world.start.z for standalone calibration")
    ap.add_argument("--gt-frame", default="x500_diffdodge_8")
    ap.add_argument("--max-age", type=float, default=0.25)  # K13 locked on D2 smoke: inf_age p99 0.152 s, max 0.168 s
    ap.add_argument("--gt-max-age", type=float, default=0.5)
    ap.add_argument("--dilate-up", type=int, default=int(os.environ.get("DD_DILATE_UP", "0")),
                    help="v3 RGB systems: extend near obstacles upward by N grid rows (DA2 top-edge blur)")
    ap.add_argument("--alt-shield", type=float, nargs=2, metavar=("Z_LO", "Z_HI"),
                    default=tuple(map(float, os.environ["DD_ALT_SHIELD"].split(","))) if os.environ.get("DD_ALT_SHIELD") else None,
                    help="v3: altitude envelope for learned systems (PD outside the band)")
    ap.add_argument("--pair-depth", type=int, default=0, help="RGB systems: also subscribe GT depth and log da2_m/gt_m grids")
    ap.add_argument("--depth-xform", type=float, nargs=2, default=(1.0, 0.0), metavar=("A", "DELTA"),
                    help="v8 dev-only: policy depth = A*d - DELTA (m) before depth_proc")
    ap.add_argument("--depth-conformal", default="", metavar="FILE:ALPHA",
                    help="v10 dev-only: policy depth = d / q(d) with conformal per-bin margins (scripts/v7/conformal_depth.py)")
    ap.add_argument("--log-io", type=int, default=1, help="write per-inference grid/state/action to policy_io.jsonl")
    ap.add_argument("--cbf", default=os.environ.get("DD_CBF", ""),
                    help="v5 runtime CBF filter, e.g. 'r=0.6,k1=2,k2=2,mem=3' (keys: diffdodge_ros.safety.CbfFilter.KEYS)")
    ap.add_argument("--policy-device", default="cpu", help="device of the policy MLP/CNN and depth_proc")
    ap.add_argument("--pos-source", choices=["gt", "ekf"], default="gt", help="policy position: Gazebo pose (mocap) or EKF")
    ap.add_argument("--ekf-settle", type=float, default=2.0, help="s of |v|<0.1 at rest before taking the EKF reference")
    ap.add_argument("--first-action-grace", type=float, default=1.0, help="position hold while the first action is prepared")
    ap.add_argument("--wall-timeout", type=float, default=240.0)
    a = ap.parse_args()
    os.makedirs(a.run_dir, exist_ok=True)
    world = json.load(open(a.world))
    rclpy.init()
    node = DodgeNode(a, world)
    ex = SingleThreadedExecutor()
    ex.add_node(node)
    try:
        while rclpy.ok() and not node.done:
            ex.spin_once(timeout_sec=0.05)
    finally:
        node.done = True
        node.pol_thread.join(timeout=2.0)   # a daemon thread inside torch/CUDA at exit aborts (rc 134)
        ex.shutdown(timeout_sec=1.0)
        if node.end_wall is not None:
            node.write_summary()
        node.trace.close()
        code = getattr(node, "end_code", 3)
        if node.io_log is not None:
            node.io_log.close()
        node.destroy_node()
        rclpy.shutdown()
    # D6: 15/48 RGB runs ended rc 134 ("terminate called without an active exception") AFTER the summary was
    # written -- std::terminate in native (torch/CUDA) static teardown while worker threads exist. All outputs are
    # closed above, so skip interpreter teardown.
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(code)


if __name__ == "__main__":
    main()
