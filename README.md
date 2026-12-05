# Language-Guided Ultrasound Probe Navigation

A ROS 2 research prototype for turning natural-language instructions into
simulated ultrasound-probe motion. It includes a local Ollama command parser,
an optional rule-based parser, a lightweight ROS visualization demo,
and a SOFA simulation of a UR5 arm scanning a patient model.

![Probe navigation visualization](image.png)
![alt text](image-1.png)

## What this project does

There are two ways to run the project:

1. **ROS probe-navigation demo** — moves a virtual probe between named torso
   regions and relative targets. RViz2 and an OpenCV image show its position
   and trajectory.
2. **SOFA bedside scan** — launches a SOFA scene with a simulated UR5 and
   ultrasound transducer. A region command plans a three-row surface scan,
   publishes joint and probe data, and generates synthetic B-mode frames.

Both launches use Ollama on 127.0.0.1:11434 by default. Text commands stay
local with the bundled configuration. No cloud API key is needed.

## Requirements

- Ubuntu with ROS 2 installed (the included `run_scan.sh` defaults to ROS 2
  Jazzy; set `ROS_DISTRO` if using another installed distribution).
- `colcon` and `rosdep` for building and installing ROS dependencies.
- A graphical desktop and RViz2 for visualization.
- `probe_nav_interfaces`, including the `ScanRegion` action used by SOFA scan
  goals. It must be built in the same ROS workspace.
- **For SOFA scans:** SOFA with the `SofaPython3` plugin enabled, and its
  `runSofa` executable available. The included scene uses Python packages
  including NumPy; the ROS package also uses NumPy and SciPy.
- Ollama with the local `qwen2.5:1.5b` model for command parsing.

## Install

With Ollama installed, check `ollama list`. If the service is stopped, run
`ollama serve` in another terminal. Download the model once with
`ollama pull qwen2.5:1.5b`.

From the root of a ROS 2 workspace:

```bash
mkdir -p ~/ros2_ws/src
cd ~/ros2_ws/src
git clone https://github.com/code100percent/probe_nav_llm.git
cd ~/ros2_ws

source /opt/ros/jazzy/setup.bash
rosdep install --from-paths src --ignore-src -r -y
colcon build --packages-up-to probe_nav_llm
source install/local_setup.bash
```

If ROS 2 is installed in a different location or you use another distribution,
source its setup file instead. After rebuilding, source
`install/local_setup.bash` again in each terminal where you run the package.

## Run the ROS probe-navigation demo

Start the parser, kinematic probe controller, visualizer, and fixed torso
transform:

```bash
ros2 launch probe_nav_llm probe_nav.launch.py
```

In another sourced terminal, open RViz2 with the project configuration:

```bash
rviz2 -d ~/ros2_ws/src/probe_nav_llm/config/rviz_config.rviz
```

Send a command from a third sourced terminal:

```bash
ros2 run probe_nav_llm send_command "scan the liver"
ros2 run probe_nav_llm send_command "move slightly left"
ros2 run probe_nav_llm send_command "go to the right kidney"
ros2 run probe_nav_llm send_command "go home"
```

The command sender also supports an interactive prompt:

```bash
ros2 run probe_nav_llm send_command
```

Watch parser/controller messages with:

```bash
ros2 topic echo /probe/feedback
```

## Run the SOFA bedside scan

Set `SOFA_ROOT` or `RUN_SOFA` to locate the SOFA executable. From the
workspace root, start the simulation in one terminal:

```bash
./src/probe_nav_llm/run_sim.sh rviz:=true
```

Leave it running. To start the showcase, use a second terminal in the workspace root:

```bash
./src/probe_nav_llm/run_scan.sh 6
```

The script sends one scan command per region and waits for retraction before
continuing. The default count is six. Larger counts repeat the region list.

To start SOFA, use a sourced terminal:

```bash
export SOFA_ROOT="/path/to/SOFA"
ros2 launch probe_nav_llm sofa_scan.launch.py \
  run_sofa:="$SOFA_ROOT/bin/runSofa"
```

Then send a command from another sourced terminal:

```bash
ros2 run probe_nav_llm send_command "scan the liver"
```

Open the synthetic ultrasound stream in a separate terminal if desired:

```bash
ros2 run rqt_image_view rqt_image_view /probe/bmode
```

The SOFA launch accepts these arguments:

| Argument | Values | Default | Description |
| --- | --- | --- | --- |
| `body` | `male`, `original` | `male` | Selects the bundled patient surface. |
| `probe_roll_deg` | degrees | `0` | Rotates the tool about its beam axis for the entire run. |
| `policy` | `learned`, `raster` | `learned` | Chooses the learned sweep order or fixed raster order. |
| `run_sofa` | Executable name or path | `runSofa` | SOFA executable to start. |
| `rviz` | `true`, `false` | `false` | Starts RViz with the SOFA visualization. |
| `rviz_view` | `sofa_scan`, `point_cloud` | `sofa_scan` | Selects the standard RViz layout or RGB-D point-cloud layout. |

For example, select the original patient and the fixed raster policy:

```bash
ros2 launch probe_nav_llm sofa_scan.launch.py \
  body:=original policy:=raster run_sofa:="$SOFA_ROOT/bin/runSofa"
```

### Scan actions

The SOFA bridge provides the `/probe/scan` action. Region goals use the
underscore keys `abdomen`, `liver`, `right_kidney`, `left_kidney`, `heart`,
and `bladder`:

```bash
ros2 action send_goal /probe/scan probe_nav_interfaces/action/ScanRegion \
  "{region: liver}" --feedback
```

The action reports the motion phase and fraction of planned waypoints
completed. Ctrl+C in the action client requests cancellation. The arm stops
the active sweep and retracts before reporting cancellation. Only one action
can own the arm at a time; topic commands sent while an action is active are
rejected. Topic commands can be used again after the action finishes.

### SOFA simulation notes

The simulated transducer follows the anterior skin surface over a three-row
scan path. The default learned policy chooses the row order and direction; the
`raster` policy uses the fixed expert order. The phantom produces repeatable
synthetic B-mode frames while the probe is in contact. The scene uses
prescribed kinematics, a static patient mesh, and a simple spring contact
estimate. The renderer approximates pulse echoes along straight beams.
Tissue deformation, robot dynamics and full-wave propagation are outside this model.

## Commands and named regions

The local Ollama parser listens on `/scan_command` and accepts these named
regions (coordinates and the relative-movement step are in meters):

| Region | Recognized names |
| --- | --- |
| Home | `home`, `center`, `centre`, `start` |
| Abdomen | `abdomen`, `belly`, `stomach` |
| Liver | `liver` |
| Right kidney | `right kidney` |
| Left kidney | `left kidney` |
| Heart | `heart`, `cardiac` |
| Bladder | `bladder` |

Relative commands such as “move left”, “go up”, “move forward” and “move
back” start from the last target (initially home). The default step is 2 cm;
“slightly”, “a bit” or “a little” halves it, while “far”, “a lot” or “much”
doubles it. Direction words can be combined, for example “slightly left and
up”. Region positions and the default step are configured in
[`config/regions.yaml`](config/regions.yaml).

## Local command parsing

Start the simulation, then use a second terminal in the workspace root.

```bash
source /opt/ros/jazzy/setup.bash
source install/local_setup.bash
ros2 run probe_nav_llm send_command "please scan the left kidney"
```

Omit the quoted command for an interactive prompt. Inspect the interpretation
with `ros2 topic echo /probe/feedback`. To use another installed local model
with structured JSON support, pass `model:=MODEL_TAG` to either launch.
Only one parser should subscribe to `/scan_command`. The lightweight demo
also accepts `use_llm_parser:=false` to explicitly select the rule parser.

The model selects a region, directions and movement size. The node resolves
these against the YAML coordinates and last published target.
A named target must match a region or recognized synonym in the command.
Unsupported responses, invalid offsets and connection failures produce feedback and no
pose. A valid model response can still misinterpret a command. Use this for
simulation only. SOFA derives contact depth from the skin surface, so a
forward/back offset cannot control indentation. The separate ScanRegion
action accepts a structured region directly and bypasses text parsing.

## ROS topics

| Topic | Message | Purpose |
| --- | --- | --- |
| `/scan_command` | `std_msgs/String` | Natural-language command input. |
| `/probe/target_pose` | `geometry_msgs/PoseStamped` | Target in `ur5_base` for SOFA or `torso_link` for the standalone navigation demo. |
| `/probe/current_pose` | `geometry_msgs/PoseStamped` | Current simulated probe pose. |
| `/probe/feedback` | `std_msgs/String` | Parser, scan, and simulator status. |
| `/probe/marker` | `visualization_msgs/Marker` | Probe marker for the ROS demo. |
| `/probe/trajectory_marker` | `visualization_msgs/Marker` | Probe trajectory for RViz2. |
| `/probe/view` | `sensor_msgs/Image` | Top-down visualization image from the ROS demo. |
| `/joint_states` | `sensor_msgs/JointState` | Simulated UR5 joint angles (SOFA mode). |
| `/probe/contact_force` | `std_msgs/Float32` | Estimated contact force (SOFA mode). |
| `/probe/bmode` | `sensor_msgs/Image` | Synthetic B-mode frames during contact (SOFA mode). |
| `/probe/organ_labels` | `sensor_msgs/Image` | Per-pixel atlas IDs aligned to B-mode (mono8). |
| `/probe/ultrasound_reference` | `sensor_msgs/Image` | Recorded teaching example selected by contact window. |
| `/probe/scan` | `probe_nav_interfaces/action/ScanRegion` | Region-based scan action (SOFA mode). |
| `/probe/arm_markers` | `visualization_msgs/MarkerArray` | UR5 links and probe markers (SOFA mode). |
| `/depth_camera/image_raw` | `sensor_msgs/Image` | Registered float depth image (SOFA mode). |
| `/depth_camera/camera_info` | `sensor_msgs/CameraInfo` | Depth and RGB camera calibration. |
| `/depth_camera/points` | `sensor_msgs/PointCloud2` | Registered RGB-D point cloud (SOFA mode). |
| `/rgb_camera/image_raw` | `sensor_msgs/Image` | Synthetic aligned RGB image (SOFA mode). |
| `/tf`, `/tf_static` | `tf2_msgs/TFMessage` | UR5, probe, and depth-camera transforms. |

## Train the scan policy

The repository includes a trained policy checkpoint at
`probe_nav_llm/assets/scan_policy.npz`. To regenerate it, run from the package
directory in a sourced workspace:

```bash
cd ~/ros2_ws/src/probe_nav_llm
python3 -m probe_nav_llm.train_scan \
  --regions config/regions.yaml \
  --output probe_nav_llm/assets/scan_policy.npz \
  --seed 42 \
  --episodes 40000
cd ~/ros2_ws
colcon build --packages-up-to probe_nav_llm
source install/local_setup.bash
```

The trainer runs behavior cloning followed by tabular Q-learning over scan
paths sampled from the bundled patient meshes. It prints the training and
held-out path-length metrics after saving the checkpoint.

## Project contents

```text
config/                 Region coordinates and RViz2 configuration
launch/                 ROS 2 launch files for both run modes
probe_nav_llm/          ROS nodes, parser, scan planner, and UR5 model
probe_nav_llm/assets/   Patient meshes, UR5 data, and policy checkpoint
scenes/                 SOFA scene
test/                   Scan-planner tests
run_scan.sh             Sequential scan showcase
run_sim.sh              SOFA simulation launcher
```

The bundled patient meshes and robot geometry retain their source and license
information in [`probe_nav_llm/assets/SOURCES.txt`](probe_nav_llm/assets/SOURCES.txt)
and [`probe_nav_llm/assets/UR-LICENSE`](probe_nav_llm/assets/UR-LICENSE).

## Tests

Run the scan-planner tests from the package directory in an environment with
the project dependencies installed:

```bash
python3 -m pytest
```

## Scope

This is an independent student simulation project and research prototype. It
is not a medical device and is not intended for diagnosis, treatment, or use
on people. The simulations and synthetic images do not establish clinical
safety or performance.

## RViz and bag playback

Build and source the workspace before starting the simulation:

```bash
cd ~/ros2_ws
colcon build --packages-up-to probe_nav_llm
source install/setup.bash
./src/probe_nav_llm/run_sim.sh rviz:=true
```

RViz opens maximized on X11 and fullscreen on Wayland-only displays. It uses
the Z-up `ur5_base` fixed frame and displays the UR5 meshes, transducer, probe
trajectory, synthetic B-mode image, RGB image, depth image, and optional
RGB-D point cloud. TF follows the SOFA joint samples from `ur5_base` to
`probe_link`. A fixed transform connects `ur5_base` to
`depth_camera_optical_frame`.

Choose a layout at launch time with `rviz_view:=sofa_scan` (the default) or
`rviz_view:=point_cloud`:

```bash
./src/probe_nav_llm/run_sim.sh rviz:=true rviz_view:=point_cloud
```

RViz starts in the **Overhead pan** view. Middle-drag in the 3D viewport to
pan, scroll to zoom, or select **Bedside orbit** in the Views panel for an
angled view. The grid spacing is 10 cm.

The **Right-side RGB camera** panel displays synthetic scene color on
`/rgb_camera/image_raw` (`rgb8`). The right-side depth camera publishes
registered `/depth_camera/image_raw` and `/depth_camera/camera_info` in
`depth_camera_optical_frame` at up to 5 Hz. Each 160 × 120 float image gives
optical-axis depth in meters, with `NaN` for empty pixels.

The default RViz layout includes **RGB-D point cloud** alongside the arm,
grid, RGB, depth, and B-mode displays. Check it in **Displays** to overlay
camera points from `/depth_camera/points`; uncheck it to hide the overlay.

### Record a scan

Start recording before sending a scan. Stop the recorder with Ctrl+C afterward:

```bash
ros2 bag record -o liver_scan --topics /depth_camera/points /tf /tf_static /rgb_camera/image_raw /depth_camera/image_raw /depth_camera/camera_info /joint_states /probe/arm_markers /probe/current_pose /probe/contact_force /probe/bmode /probe/feedback /probe/scan/_action/feedback /probe/scan/_action/status --include-hidden-topics
```

Marker descriptions repeat once per second so recordings can start mid-session.

### Play back a recording

For offline playback, close the live simulator and start RViz in one terminal.
Play the recorded telemetry in another terminal with the same workspace sourced:

```bash
rviz2 -d "$(ros2 pkg prefix --share probe_nav_llm)/config/sofa_scan.rviz" --ros-args -p use_sim_time:=true
```

```bash
ros2 bag play liver_scan --clock
```

The workspace supplies the UR5 mesh resources for offline viewing.

The **RGB-D camera pose** window opens with the graphical SOFA launch. Adjust
lateral position, head/foot position and height in centimetres, or roll,
pitch and yaw in degrees relative to the initial camera pose. Release the
slider or pause briefly to apply. **Reset to default pose** restores all six
offsets to the values in `config/camera_pose.yaml`. Edit this file and restart
`run_sim.sh` to change the startup pose. Slider changes are temporary.
Set `camera_controls:=false` to launch without the window.

### RGB-D body perception

The graphical SOFA launch starts `perception_node` automatically. Press Q or
Escape in the OpenCV window to close the display. The node keeps publishing
`/perception/annotated` (BGR8). Launch with `perception:=false` to disable it.
To run separately in a sourced workspace, use
`ros2 run probe_nav_llm perception_node`. Append
`--ros-args -p show_window:=false` for headless publishing.

The node synchronizes `/rgb_camera/image_raw`, `/depth_camera/image_raw` and
`/depth_camera/camera_info` by timestamp and uses the matching camera TF.
It identifies the simulator's skin material and classifies visible 3D points
using approximate boundaries for the two supine meshes. Left and right are
the patient's sides. Regions with fewer than 12 pixels have no callout.
This assumes the fixed patient placement and material used by this simulator.
It cannot identify internal organs or interpret real patient images.

### Fixed phantom scan windows

In `torso_link`, negative Y is patient-right (liver and right kidney) and
positive Y is patient-left (heart and left kidney). Relative probe commands
use these patient sides regardless of the camera angle.

White patches in the perception window show visible parts of the configured
30 × 20 mm scan footprints. Colored labels describe broader surface regions.
Camera motion changes the projection only. The probe follows the selected
mesh's surface at each sweep point. Editing a target moves the probe over
the fixed anatomy. It does not move an organ.

### Pose-dependent B-mode

Run `bash src/probe_nav_llm/run_sim.sh rviz:=true probe_roll_deg:=90`
from the workspace root for a longitudinal sweep. Use 0 for transverse.
The default RViz B-mode panel shows `/probe/bmode`. The bridge uses flange
forward kinematics and the simulated tip location. Tool X spans the image,
tool Z points into the patient. The 62-degree curved array samples 144 beams
to 175 mm depth, then scan-converts to 336 × 280 pixels. The last frame stays visible for five seconds after contact ends. The
scan planner holds roll constant throughout each sweep.

The segmented volume comes from [TotalSegmentator v2.0.1 case s0287](https://doi.org/10.5281/zenodo.10047292).
It is fitted to each body using superior and lateral landmarks and the
anterior and posterior skin intersections. The fit is approximate. Both
meshes share the same internal anatomy. To rebuild the packaged volume, run
`python3 tools/build_atlas.py /path/to/s0287/segmentations` in this package.
The source masks are cropped and combined in their original voxel grid.

`/probe/organ_labels` shares the image timestamp and pixel grid. Values are
0 for background or unsegmented tissue, 1 liver, 2 right kidney, 3 left
kidney, 4 heart, 5 bladder, 6 spleen, 7 pancreas, 8 stomach, 9 colon, 10 small
bowel, 11 aorta, 12 inferior vena cava, 13 left lower lung and 14 right lower
lung. The atlas stores the names in this order.

The CPU renderer uses fixed volumetric scatterers, interface reflection,
two-way attenuation, transmission loss, finite beam width, RMS envelope
detection, gain and log compression. Material parameters are illustrative.
The whole-organ masks lack internal heart chambers and fine renal anatomy.
There is no cardiac motion, blood flow, refraction or full-wave solver.
These simulated images are intended for software testing only.

### Recorded ultrasound references

Enable **Recorded reference** in RViz for `/probe/ultrasound_reference`.
This optional display selects independent recordings by contact window.
The heart is a four-chamber cine loop. Other targets show stills, including
an abdominal aorta view and a bladder with a Foley catheter. These examples
do not drive the renderer. See [source credits](probe_nav_llm/assets/SOURCES.txt).

### Scan timing

Edit [scan_config.yaml](config/scan_config.yaml) and restart `run_sim.sh`.
The wrapper reads the source file directly. Set `PROBE_SCAN_CONFIG` to use
another file. Direct ROS launches use the installed copy by default.

The probe travels at 60 mm/s and pauses for 2 seconds on contact. It follows
the sweep at up to 10 mm/s, slowing down to spend at least 15 seconds on the
path. Set `minimum_sweep_s` to 0 to use the configured speed alone. The
motion timing uses simulation time. The final B-mode and organ label frames
remain visible for 5 seconds after the last contact frame, then clear.
This display hold does not delay retraction or a new scan.
