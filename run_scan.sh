#!/usr/bin/env bash
# Start the bedside scene and issue one natural-language scan command.
set -eo pipefail

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    echo 'Usage: ./run_scan.sh ["scan the liver"]'
    echo 'Optional environment settings: SOFA_ROOT, RUN_SOFA, ROS_DISTRO'
    exit 0
fi
command_text="${*:-scan the liver}"
package_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
workspace=$(cd -- "$package_dir/../.." && pwd)
if [[ ! -f "$workspace/install/local_setup.bash" ]]; then
    echo "Build probe_nav_llm with colcon from $workspace first." >&2
    exit 1
fi
source "/opt/ros/${ROS_DISTRO:-jazzy}/setup.bash"
source "$workspace/install/local_setup.bash"

local_sofa="$HOME/dev/robotic_arms_ws/src/sofa_liver_biopsy/.sofa/SOFA_v25.12.00_Linux"
if [[ -z ${SOFA_ROOT:-} && -d $local_sofa ]]; then
    export SOFA_ROOT="$local_sofa"
fi
run_sofa=${RUN_SOFA:-${SOFA_ROOT:+$SOFA_ROOT/bin/}runSofa}
if ! command -v "$run_sofa" >/dev/null; then
    echo 'Set SOFA_ROOT to your SOFA installation or RUN_SOFA to the runSofa executable.' >&2
    exit 1
fi

launch_pid=
sender_pid=
cleanup() {
    if [[ -n $sender_pid ]]; then
        kill -TERM "$sender_pid" 2>/dev/null || true
        wait "$sender_pid" 2>/dev/null || true
    fi
    if [[ -n $launch_pid ]]; then
        kill -TERM "$launch_pid" 2>/dev/null || true
        wait "$launch_pid" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

ros2 launch probe_nav_llm sofa_scan.launch.py "run_sofa:=$run_sofa" &
launch_pid=$!

# The first live pose confirms the simulator has started animating. Match the
# command subscriber as well so a slow launch cannot lose the first command.
python3 - "$command_text" <<'PY' &
import sys
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String

rclpy.init(args=[])
node = rclpy.create_node('bedside_scan_sender')
publisher = node.create_publisher(String, '/scan_command', 10)
ready = []
node.create_subscription(PoseStamped, '/probe/current_pose', lambda _: ready.append(True), 1)
deadline = time.monotonic() + 90
try:
    while not (ready and publisher.get_subscription_count() and
               node.count_publishers('/probe/target_pose') and
               node.count_subscribers('/probe/target_pose')):
        if time.monotonic() >= deadline:
            sys.exit('Timed out waiting for the SOFA pose stream and scan parser.')
        rclpy.spin_once(node, timeout_sec=0.2)
    publisher.publish(String(data=sys.argv[1]))
    if not publisher.wait_for_all_acked(rclpy.duration.Duration(seconds=5)):
        sys.exit('Timed out waiting for scan command delivery.')
    print(f'Sent "{sys.argv[1]}". Close SOFA or press Ctrl+C to exit.', flush=True)
finally:
    node.destroy_node()
    rclpy.try_shutdown()
PY
sender_pid=$!
status=0
wait -n -p finished "$launch_pid" "$sender_pid" || status=$?
if [[ $finished == "$launch_pid" ]]; then
    launch_pid=
    echo 'SOFA launch exited before command delivery finished.' >&2
    exit 1
fi
sender_pid=
if (( status != 0 )); then exit "$status"; fi
wait "$launch_pid"
launch_pid=
