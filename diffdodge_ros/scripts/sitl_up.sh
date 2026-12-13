#!/usr/bin/env bash
# Isolated PX4 SITL for DiffDodge (CONTRACT H8): gz partition "diffdodge", PX4 instance 8, XRCE UDP 8900,
# ROS_DOMAIN_ID 78, namespace /px4_8. Never touches instance 0 (another vehicle) or 7 (PerchPilot).
# usage: sitl_up.sh --world W.sdf --run-dir DIR [--pose x,y,z,r,p,y] [--no-bridge] [--no-depth-bridge] [--model x500_diffdodge]
set -euo pipefail
HERE=$(cd "$(dirname "$0")/../.." && pwd)
PX4_DIR=${PX4_DIR:-/home/sup/PX4-Autopilot}
WORLD= RUN= POSE="1,0,0.25,0,0,0" BRIDGE=1 DEPTH_BRIDGE=1 MODEL=x500_diffdodge
while [ $# -gt 0 ]; do
  case $1 in
    --world) WORLD=$2; shift 2;; --run-dir) RUN=$2; shift 2;; --pose) POSE=$2; shift 2;;
    --no-bridge) BRIDGE=0; shift;; --no-depth-bridge) DEPTH_BRIDGE=0; shift;; --model) MODEL=$2; shift 2;; *) echo "unknown arg $1" >&2; exit 2;;
  esac
done
[ -f "$WORLD" ] && [ -n "$RUN" ] || { echo "need --world FILE --run-dir DIR" >&2; exit 2; }
for port in 8900; do
  if ss -lun | grep -q ":$port\b"; then echo "UDP $port busy - another diffdodge SITL running?" >&2; exit 3; fi
done
mkdir -p "$RUN/px4_i8"
: > "$RUN/pids"
export GZ_PARTITION=diffdodge ROS_DOMAIN_ID=78
export GZ_SIM_RESOURCE_PATH="$HERE/diffdodge/gz/models:$PX4_DIR/Tools/simulation/gz/models${GZ_SIM_RESOURCE_PATH:+:$GZ_SIM_RESOURCE_PATH}"
export SDF_PATH="$GZ_SIM_RESOURCE_PATH"
cp "$WORLD" "$RUN/world.sdf"
gz sim -r -s --headless-rendering "$RUN/world.sdf" > "$RUN/gz.log" 2>&1 &
echo "gz $!" >> "$RUN/pids"
for _ in $(seq 1 60); do gz service -l 2>/dev/null | grep -q "^/world/dd/create$" && break; sleep 0.5; done
gz service -l 2>/dev/null | grep -q "^/world/dd/create$" || { echo "gz world dd not up (see $RUN/gz.log)" >&2; exit 4; }

MicroXRCEAgent udp4 -p 8900 > "$RUN/agent.log" 2>&1 &
echo "agent $!" >> "$RUN/pids"

PX4_GZ_STANDALONE=1 PX4_SYS_AUTOSTART=4001 PX4_SIM_MODEL="gz_$MODEL" PX4_GZ_WORLD=dd PX4_GZ_MODEL_NAME='' \
PX4_GZ_MODEL_POSE="$POSE" PX4_UXRCE_DDS_PORT=8900 \
  "$PX4_DIR/build/px4_sitl_default/bin/px4" -d -i 8 -w "$RUN/px4_i8" "$PX4_DIR/build/px4_sitl_default/etc" \
  > "$RUN/px4.log" 2>&1 &
echo "px4 $!" >> "$RUN/pids"

if [ "$BRIDGE" = 1 ]; then
  set +u; source /opt/ros/jazzy/setup.bash; set -u
  depth_args=()
  if [ "$DEPTH_BRIDGE" = 1 ]; then
    depth_args+=('/dd/rgbd/depth_image@sensor_msgs/msg/Image[gz.msgs.Image')
  fi
  ros2 run ros_gz_bridge parameter_bridge \
    '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock' \
    '/dd/rgbd/image@sensor_msgs/msg/Image[gz.msgs.Image' \
    "${depth_args[@]}" \
    '/dd/rgbd/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo' \
    "/model/${MODEL}_8/pose@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V" \
    --ros-args -r "/model/${MODEL}_8/pose:=/dd/gt_pose" > "$RUN/bridge.log" 2>&1 &
  echo "bridge $!" >> "$RUN/pids"
fi
echo "started diffdodge SITL; run dir $RUN"; cat "$RUN/pids"
