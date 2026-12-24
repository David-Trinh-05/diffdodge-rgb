"""R21: diffdodge_ros/eval.py with one more RGB arm, 'rgb_e2e', flown by scripts/r21/node_e2e.py (same pattern as scripts/r20/eval_anchor.py).

diffdodge_ros/eval.py is imported unchanged (hashed by every test lock); this module adds the system name and replaces
E._sitl_attempt by a copy whose only change is the node module of the 'rgb_e2e' arm. Every other arm runs
`-m diffdodge_ros.node` with the original command line. Same arguments as diffdodge_ros.eval.
"""
from pathlib import Path
import subprocess
import sys

import diffdodge_ros.eval as E

E2E = "rgb_e2e"


def _sitl_attempt(args, system, policy, world_path, run):
    sitl = run / "sitl"
    down = ["bash", str(E.SCRIPTS / "sitl_down.sh"), "--run-dir", str(sitl)]
    try:
        x, y, _ = E._read_json(world_path)["start"]
        up = ["bash", str(E.SCRIPTS / "sitl_up.sh"), "--world", str(world_path.with_suffix(".sdf")),
              "--pose", f"{x},{y},0.25,0,0,0", "--run-dir", str(sitl)]
        pair = system.startswith("rgb_") and getattr(args, "pair_depth", 0)
        if system.startswith("rgb_") and not pair:
            up.append("--no-depth-bridge")
        E._command(up, run / "sitl_up.log")
        module = "scripts.r21.node_e2e" if system == E2E else "diffdodge_ros.node"   # the only change
        node = [sys.executable, "-m", module, "--system", system, "--world", str(world_path),
                "--policy", str(policy), "--da2", str(args.da2_for.get(system, args.da2)), "--run-dir", str(run),
                "--t-max", f"{args.t_max:g}"]
        for flag, value, default in (("--log-io", args.log_io, 1), ("--ekf-settle", args.ekf_settle, 2.0),
                                     ("--cmd-mode", args.cmd_mode, "acceleration")):
            if value != default:
                node.extend([flag, str(value)])
        if system in args.depth_xform_for:
            node.extend(["--depth-xform", *map(str, args.depth_xform_for[system])])
        if system in args.depth_conformal_for:
            node.extend(["--depth-conformal", args.depth_conformal_for[system]])
        if pair:
            node.extend(["--pair-depth", "1"])
        try:
            E._command(node, run / "node.log", args.timeout)
        except subprocess.CalledProcessError:
            summary = run / "node_summary.json"
            if not summary.is_file():
                raise
    finally:
        E._command(down, Path("/dev/null"))


E.SYSTEMS = tuple(E.SYSTEMS) + (E2E,)      # read by E.main's argparse and checks at call time
E._sitl_attempt = _sitl_attempt            # E._trial looks it up in its module globals


if __name__ == "__main__":
    E.main()
