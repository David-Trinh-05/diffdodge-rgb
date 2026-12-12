"""D1 PX4 probe + acceleration-loop calibration (K5, K6, CONTRACT H1/H8).

Takeoff in offboard position mode, then offboard ACCELERATION mode (position/velocity = NaN):
  1. 5 s zero-acceleration hover  -> z / xy drift (K5 gate: |dz| <= 0.3 m)
  2. pulses +-A for 0.5 s on each NED axis (repeats), with -k*v damping between pulses
Fits K, delay d and first-order tau on velocity, per axis and pooled; checks signs; logs ACKs.

python3 -m diffdodge_ros.calibrate --ns /px4_8 --mode acceleration --repeats 5 --out calib.json
(needs: source /opt/ros/jazzy/setup.bash; source ~/ws_px4/install/setup.bash; ROS_DOMAIN_ID=78)
"""
import argparse
import json
import math
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from px4_msgs.msg import (OffboardControlMode, TrajectorySetpoint, VehicleCommand, VehicleCommandAck,
                          VehicleLocalPosition, VehicleStatus)

NAN3 = [math.nan] * 3
YAW_NED = math.pi / 2   # camera / course along ENU +x (= NED east)


class Calib(Node):
    def __init__(self, ns, sysid, mode):
        super().__init__("dd_calibrate")
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         history=HistoryPolicy.KEEP_LAST, depth=1)
        self.ns, self.sysid, self.cmd_mode = ns, sysid, mode
        self.p_mode = self.create_publisher(OffboardControlMode, ns + "/fmu/in/offboard_control_mode", qos)
        self.p_traj = self.create_publisher(TrajectorySetpoint, ns + "/fmu/in/trajectory_setpoint", qos)
        self.p_cmd = self.create_publisher(VehicleCommand, ns + "/fmu/in/vehicle_command", qos)
        self.status = self.lpos = None
        self.acks = []
        self.create_subscription(VehicleStatus, ns + "/fmu/out/vehicle_status_v1", self._st, qos)
        self.create_subscription(VehicleStatus, ns + "/fmu/out/vehicle_status", self._st, qos)
        self.create_subscription(VehicleLocalPosition, ns + "/fmu/out/vehicle_local_position", self._lp, qos)
        self.create_subscription(VehicleCommandAck, ns + "/fmu/out/vehicle_command_ack", self._ack, qos)
        self.events, self.samples = [], []
        self.t0 = time.monotonic()
        self.sp = dict(kind="pos", pos=None, acc=[0.0, 0.0, 0.0])

    def _st(self, m):
        self.status = m

    def _lp(self, m):
        self.lpos = m

    def _ack(self, m):
        self.acks.append(dict(t=self.t(), command=int(m.command), result=int(m.result)))

    def t(self):
        return round(time.monotonic() - self.t0, 4)

    def ev(self, name, **kw):
        st = self.status
        rec = dict(t=self.t(), event=name, arming_state=int(st.arming_state) if st else None,
                   nav_state=int(st.nav_state) if st else None,
                   z=round(self.lpos.z, 3) if self.lpos else None, **kw)
        self.events.append(rec)
        self.get_logger().info(json.dumps(rec))

    def now_us(self):
        return int(self.get_clock().now().nanoseconds / 1000)

    def cmd(self, command, p1=0.0, p2=0.0, p7=0.0):
        m = VehicleCommand()
        m.timestamp = self.now_us()
        m.command, m.param1, m.param2, m.param7 = command, float(p1), float(p2), float(p7)
        m.target_system, m.target_component, m.source_system, m.source_component = self.sysid, 1, 1, 1
        m.from_external = True
        self.p_cmd.publish(m)

    def publish(self):
        """Heartbeat (OffboardControlMode) + setpoint; called by the loop at 50 Hz."""
        m = OffboardControlMode()
        m.timestamp = self.now_us()
        s = TrajectorySetpoint()
        s.timestamp = m.timestamp
        s.yaw = YAW_NED
        if self.sp["kind"] == "pos":
            m.position = True
            s.position = [float(v) for v in self.sp["pos"]]
            s.velocity, s.acceleration = NAN3, NAN3
        elif self.cmd_mode == "acceleration":
            m.acceleration = True
            s.position, s.velocity = NAN3, NAN3
            s.acceleration = [float(v) for v in self.sp["acc"]]
        else:  # K5(b) velocity + acceleration feed-forward
            m.velocity = True
            v = np.array([self.lpos.vx, self.lpos.vy, self.lpos.vz]) + np.array(self.sp["acc"]) / 15.0
            s.position = NAN3
            s.velocity = [float(x) for x in v]
            s.acceleration = [float(x) for x in self.sp["acc"]]
        self.p_mode.publish(m)
        self.p_traj.publish(s)

    def record(self, phase):
        lp = self.lpos
        if lp is None:
            return
        self.samples.append([self.t(), phase, *self.sp["acc"], lp.x, lp.y, lp.z, lp.vx, lp.vy, lp.vz, lp.ax, lp.ay, lp.az,
                             int(self.status.nav_state) if self.status else -1])

    def run_for(self, secs, update=None, phase="", hz=50):
        end = time.monotonic() + secs
        while time.monotonic() < end and rclpy.ok():
            t1 = time.monotonic()
            rclpy.spin_once(self, timeout_sec=0)
            if update:
                update()
            self.publish()
            self.record(phase)
            time.sleep(max(0.0, 1.0 / hz - (time.monotonic() - t1)))

    def wait(self, cond, timeout, what):
        end = time.monotonic() + timeout
        while time.monotonic() < end and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.05)
            if cond():
                return True
            if self.sp["pos"] is not None:
                self.publish()
        self.ev("timeout", what=what)
        return False


def fit_axis(t, a_cmd, v, segs, dts=np.arange(0.0, 0.205, 0.005), taus=np.arange(0.01, 0.41, 0.01)):
    """Grid fit (d, tau) with closed-form K of v' = a_act, a_act' = (K a_cmd(t-d) - a_act)/tau, on velocity
    increments inside each pulse segment."""
    from scipy.signal import lfilter
    dt = 0.005
    tt = np.arange(t[0], t[-1], dt)
    ac = np.interp(tt, t, a_cmd)
    vm = np.interp(tt, t, v)
    idx = [tuple(np.searchsorted(tt, [s0, s1])) for (s0, s1) in segs]
    idx = [(i0, i1) for i0, i1 in idx if i1 - i0 >= 10]
    best = (np.inf, None)
    for d in dts:
        ac_d = np.interp(tt - d, tt, ac, left=0.0)
        for tau in taus:
            al = min(1.0, dt / tau)
            a = lfilter([al], [1.0, -(1.0 - al)], ac_d)
            X, Y = [], []
            for i0, i1 in idx:
                X.append(np.cumsum(a[i0:i1]) * dt)
                Y.append(vm[i0:i1] - vm[i0])
            if not X:
                continue
            X, Y = np.concatenate(X), np.concatenate(Y)
            K = float((X * Y).sum() / max((X * X).sum(), 1e-9))
            mse = float(((K * X - Y) ** 2).mean())
            if mse < best[0]:
                best = (mse, dict(K=round(K, 3), delay_s=round(float(d), 3), tau=round(float(tau), 3)))
    return best[1], float(np.sqrt(best[0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", default="/px4_8")
    ap.add_argument("--sysid", type=int, default=9, help="MAV_SYS_ID = instance + 1")
    ap.add_argument("--mode", default="acceleration", choices=["acceleration", "velocity"])
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--amp", type=float, default=2.0)
    ap.add_argument("--alt", type=float, default=1.5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rclpy.init()
    n = Calib(a.ns, a.sysid, a.mode)
    out = dict(schema="dd-calib-v1", ns=a.ns, mode=a.mode, repeats=a.repeats, amp=a.amp)
    try:
        ok = n.wait(lambda: n.lpos is not None and n.lpos.xy_valid and n.lpos.z_valid and n.lpos.v_xy_valid
                    and n.status is not None, 90, "ekf_valid")
        out["topics_ok"] = bool(n.lpos is not None and n.status is not None)
        if not ok:
            raise RuntimeError("no valid local position / status under " + a.ns)
        x0, y0 = n.lpos.x, n.lpos.y
        n.sp.update(kind="pos", pos=[x0, y0, -a.alt])
        n.run_for(1.5, phase="prestream")
        n.cmd(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1, 6)
        n.run_for(0.5, phase="prestream")
        n.cmd(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1)
        n.ev("arm_sent")
        n.run_for(8.0, phase="takeoff")
        n.ev("hover_reached", ekf_z=round(n.lpos.z, 3))
        out["offboard"] = bool(n.status and n.status.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD)
        out["armed"] = bool(n.status and n.status.arming_state == VehicleStatus.ARMING_STATE_ARMED)

        # 1. zero-acceleration hover drift (K5 gate)
        p_start = np.array([n.lpos.x, n.lpos.y, n.lpos.z])
        n.sp.update(kind="acc", acc=[0.0, 0.0, 0.0])
        n.run_for(5.0, phase="zero_acc")
        p_end = np.array([n.lpos.x, n.lpos.y, n.lpos.z])
        out["zero_acc_drift_m"] = [round(float(v), 3) for v in (p_end - p_start)]
        out["still_offboard_in_acc"] = bool(n.status.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD)

        # 2. pulses with velocity damping between them
        def damp():
            n.sp["acc"] = [-1.5 * n.lpos.vx, -1.5 * n.lpos.vy, -1.5 * (n.lpos.vz) - 1.0 * (n.lpos.z + a.alt)]

        segs = {0: [], 1: [], 2: []}
        for axis in (0, 1, 2):
            amp = a.amp if axis < 2 else 0.75 * a.amp
            for r in range(a.repeats):
                for sign in (1, -1):
                    n.run_for(1.2, update=damp, phase=f"damp{axis}")
                    acc = [0.0, 0.0, 0.0]
                    acc[axis] = sign * amp
                    n.sp["acc"] = acc
                    t_on = n.t()
                    n.run_for(0.5, phase=f"pulse{axis}")
                    n.sp["acc"] = [0.0, 0.0, 0.0]
                    n.run_for(0.4, phase=f"post{axis}")
                    segs[axis].append((t_on - 0.1, n.t()))
        n.run_for(1.5, update=damp, phase="damp_end")
        out["still_offboard_after_pulses"] = bool(n.status.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD)

        # land
        n.sp.update(kind="pos", pos=[n.lpos.x, n.lpos.y, -a.alt])
        n.run_for(2.0, phase="rehold")
        n.cmd(VehicleCommand.VEHICLE_CMD_NAV_LAND)
        n.run_for(8.0, phase="land")
        n.cmd(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 0)
        n.run_for(1.0, phase="disarm")
    except Exception as e:  # keep the log
        out["error"] = repr(e)
    finally:
        S = np.array([[s[0]] + s[2:] for s in n.samples], dtype=float) if n.samples else np.zeros((0, 14))
        phases = [s[1] for s in n.samples]
        out["events"], out["acks"] = n.events, n.acks
        out["n_samples"] = len(n.samples)
        if len(S) and "error" not in out:
            t, acmd, vel = S[:, 0], S[:, 1:4], S[:, 7:10]
            fits, signs = {}, {}
            for axis, name in enumerate("xyz"):
                fit, rms = fit_axis(t, acmd[:, axis], vel[:, axis], segs[axis])
                fits[name] = dict(**(fit or {}), rms_v=round(rms, 4))
                # sign: mean velocity change over each pulse vs commanded sign
                agree = []
                for (s0, s1) in segs[axis]:
                    i0, i1 = np.searchsorted(t, [s0 + 0.1, s1])
                    cmd = np.sign(acmd[i0:i0 + 5, axis].mean())
                    agree.append(bool(np.sign(vel[i1 - 1, axis] - vel[i0, axis]) == cmd))
                signs[name] = f"{sum(agree)}/{len(agree)}"
            out["fit_ned"] = fits
            out["sign_agree_ned"] = signs
            ks = [f for f in fits.values() if "K" in f]
            if ks:
                out["K"] = round(float(np.median([f["K"] for f in ks])), 3)
                out["delay_s"] = round(float(np.median([f["delay_s"] for f in ks])), 3)
                out["tau"] = round(float(np.median([f["tau"] for f in ks])), 3)
        json.dump(out, open(a.out, "w"), indent=1)
        np.save(a.out.replace(".json", "_samples.npy"), S)
        json.dump(phases, open(a.out.replace(".json", "_phases.json"), "w"))
        print(json.dumps({k: v for k, v in out.items() if k not in ("events", "acks")}, indent=1))
        n.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
