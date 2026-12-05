#!/usr/bin/env bash
set -eo pipefail
usage() { echo 'Usage: run_scan.sh [number of scans] (default: 6)'; }
if [[ ${1:-} == --help || ${1:-} == -h ]]; then usage; exit 0; fi
if (( $# > 1 )) || [[ ! ${1-6} =~ ^[1-9][0-9]*$ ]]; then usage >&2; exit 2; fi
package_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
workspace=$(cd -- "$package_dir/../.." && pwd)
if [[ ! -f "$workspace/install/local_setup.bash" ]]; then
    echo "Build probe_nav_llm with colcon from $workspace first." >&2
    exit 1
fi
source "/opt/ros/${ROS_DISTRO:-jazzy}/setup.bash"
source "$workspace/install/local_setup.bash"

exec python3 - "${1-6}" "$package_dir/config/regions.yaml" <<'PYTHON'
import sys
import time
import yaml
import rclpy
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String

count = int(sys.argv[1])
with open(sys.argv[2]) as config:
    regions = [r.replace('_', ' ') for r in yaml.safe_load(config)['regions'] if r != 'home']
rclpy.init(args=[])
node = rclpy.create_node('scan_showcase')
publisher = node.create_publisher(String, '/scan_command', 10)
state = dict(live=False, accepted=False, done=False, error=None)

def feedback(msg):
    if msg.data == 'Arm trajectory accepted':
        state['accepted'] = True
    elif msg.data == 'Arm trajectory complete, probe retracted.' and state['accepted']:
        state['done'] = True
    elif msg.data.startswith('Ollama parse failed') or 'outside' in msg.data or 'cannot reach' in msg.data or 'beyond' in msg.data:
        state['error'] = msg.data

def wait_for(condition, failure):
    deadline = time.monotonic() + 90
    while not condition():
        if state['error'] or time.monotonic() >= deadline:
            sys.exit(state['error'] or failure)
        rclpy.spin_once(node, timeout_sec=.2)

node.create_subscription(String, '/probe/feedback', feedback, 10)
node.create_subscription(PoseStamped, '/probe/current_pose', lambda _: state.update(live=True), 1)
try:
    wait_for(lambda: state['live'] and publisher.get_subscription_count()
             and node.count_subscribers('/probe/target_pose'),
             'No active scan pipeline. Start SOFA and the ROS parser first.')
    for i in range(count):
        command = 'scan the ' + regions[i % len(regions)]
        state.update(accepted=False, done=False)
        print(f'[{i+1}/{count}] {command}', flush=True)
        publisher.publish(String(data=command))
        wait_for(lambda: state['done'], f'Timed out waiting for completion of "{command}".')
        print('Complete, probe retracted.', flush=True)
except KeyboardInterrupt:
    sys.exit(130)
finally:
    node.destroy_node()
    rclpy.try_shutdown()
PYTHON
