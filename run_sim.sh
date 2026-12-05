#!/usr/bin/env bash
# Launch the bedside SOFA simulation. Forward optional ROS launch arguments.
set -eo pipefail

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    echo 'Usage: run_sim.sh [body:=male|original] [policy:=learned|raster] [rviz:=true|false] [model:=qwen2.5:1.5b] [probe_roll_deg:=0]'
    echo 'Set RUN_SOFA or SOFA_ROOT to select a SOFA installation.'
    exit 0
fi

package_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
workspace=$(cd -- "$package_dir/../.." && pwd)
export PROBE_CAMERA_CONFIG="${PROBE_CAMERA_CONFIG:-$package_dir/config/camera_pose.yaml}"
export PROBE_SCAN_CONFIG="${PROBE_SCAN_CONFIG:-$package_dir/config/scan_config.yaml}"
if [[ ! -f "$workspace/install/local_setup.bash" ]]; then
    echo "Build probe_nav_llm with colcon from $workspace first." >&2
    exit 1
fi
source "/opt/ros/${ROS_DISTRO:-jazzy}/setup.bash"
source "$workspace/install/local_setup.bash"

local_sofa="$HOME/dev/robotic_arms_ws/src/sofa_liver_biopsy/.sofa/SOFA_v25.12.00_Linux"
if [[ -z ${SOFA_ROOT:-} && -x "$local_sofa/bin/runSofa" ]]; then
    export SOFA_ROOT="$local_sofa"
fi
run_sofa=${RUN_SOFA:-${SOFA_ROOT:+$SOFA_ROOT/bin/}runSofa}
if ! command -v "$run_sofa" >/dev/null; then
    echo 'Set SOFA_ROOT to your SOFA installation or RUN_SOFA to the runSofa executable.' >&2
    exit 1
fi
exec ros2 launch probe_nav_llm sofa_scan.launch.py "run_sofa:=$run_sofa" "$@"
