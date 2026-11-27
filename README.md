# Language-Guided Autonomous Probe Navigation (ROS2)

A proof-of-concept pipeline that turns natural-language scanning instructions
("scan the liver", "move slightly left") into simulated ultrasound probe
motion, with live visualization in RViz2 and OpenCV.

```
 /scan_command (String)
        │
        ▼
┌────────────────────┐      /probe/target_pose (PoseStamped)
│ language_parser_    │ ───────────────────────────────────┐
│ node                │                                    │
└────────────────────┘                                     ▼
                                                ┌────────────────────┐
                                                │ probe_controller_  │
                                                │ node               │
                                                └────────────────────┘
                                                   │ /probe/current_pose
                                                   │ TF: torso_link→probe_link
                                                   │ /probe/marker
                                                   ▼
                                                ┌────────────────────┐
                                                │ trajectory_        │
                                                │ visualizer_node    │
                                                └────────────────────┘
                                                   │ /probe/trajectory_marker (RViz)
                                                   │ /probe/view (OpenCV image)
```
Results:


![alt text](image.png)
<img width="1920" height="1080" alt="Screenshot from 2026-06-20 23-08-42" src="https://github.com/user-attachments/assets/c03967d4-8302-4a19-96e5-7bf47a9d5e37" />


[Screencast from 06-20-2026 11:07:27 PM.webm](https://github.com/user-attachments/assets/b57cdc72-fb8d-4d1d-b853-ef878d8162e5)



## Autonomous arm scanning in SOFA

The SOFA launch runs the rule-based parser and a six-axis Universal Robots UR5
on a bedside table beside a wheeled stretcher. The supine MakeHuman patient rests with both arms alongside the torso. A 100 mm ultrasound transducer is
mounted on the wrist flange. Each named region starts a 30 × 20 mm three-pass
raster. The planner intersects rays with the anterior skin triangles and follows
their contour with a fixed probe attitude. The arm retracts before moving to a
new region. The region's Y and Z set the raster centre, and skin height sets
scan depth. The home target parks the probe above the body.

From the built workspace, start the scene and send a command in one terminal:

```bash
./src/probe_nav_llm/run_scan.sh "scan the left kidney"
```

With no arguments, the script sends “scan the liver”. Close SOFA or press Ctrl+C
to end the session.

On this workstation, run the following from the workspace root (ROS 2 Jazzy,
SOFA 25.12 with SofaPython3, Linux, and a graphical desktop):

```bash
source /opt/ros/jazzy/setup.bash
colcon build --packages-select probe_nav_llm
source install/local_setup.bash
export SOFA_ROOT="$HOME/dev/robotic_arms_ws/src/sofa_liver_biopsy/.sofa/SOFA_v25.12.00_Linux"
ros2 launch probe_nav_llm sofa_scan.launch.py run_sofa:="$SOFA_ROOT/bin/runSofa"
```

Available patient bodies

| Launch value | Patient model |
| --- | --- |
| `male` (default) | Adult male MakeHuman body |
| `original` | Original MakeHuman patient |

Append `body:=original` to the launch command to select the original patient.
The skin mesh, mattress, blanket, scan trajectory and contact estimates all
use the selected body.

On another machine, point `SOFA_ROOT` to the SOFA installation. Its
SofaPython3 interpreter needs NumPy and access to the installed
`probe_nav_llm` Python package. The ROS bridge and SOFA run in separate
processes and exchange targets and measured kinematic poses over a local socket.

In another terminal with ROS and the workspace sourced:

```bash
ros2 run probe_nav_llm send_command "scan the liver"
ros2 run rqt_image_view rqt_image_view /probe/bmode
```

Open the image viewer before sending a command to watch the full acquisition.
The arm publishes six UR5 joint angles (rad) on `/joint_states`,
the tip pose on `/probe/current_pose`, and normal force (N) on
`/probe/contact_force`. Listen to `/probe/feedback` for completion. B-mode
frames are published only in contact. They sample a seeded 3D speckle texture
with two ellipsoidal inclusions and depth attenuation. The phantom uses a
linear spring approximation (1 N/mm, 2 mm commanded indentation). This demo
uses prescribed kinematics, synthetic images, and a static human skin surface.
It does not model acoustic propagation or arm dynamics.

### Learned scan policy

The default `policy:=learned` selects the order and direction of three contact
sweeps for each region. Its observations are the completed rows and the nearest
row endpoint to the probe. Region coordinates come from the language parser.
Skin geometry, probe attitude, contact depth, retraction and UR5 inverse
kinematics are supplied by the simulator. B-mode images are outputs of a scan.
Use `policy:=raster` for the original fixed-order expert.

The bundled NumPy checkpoint was trained on CPU. Behavior cloning estimates
categorical action probabilities from expert raster traces, which initialize
a tabular Q-learning policy. Each action sweeps an unvisited row. The episodic
reward gives five points per row and subtracts the approach, transfer and sweep
length in centimetres. Training uses a lightweight environment derived from the
two patient meshes. The checkpoint is loaded by the SOFA scene at launch.

To reproduce training, run this from the workspace root after sourcing ROS:

```bash
cd src/probe_nav_llm
python3 -m probe_nav_llm.train_scan --regions config/regions.yaml \
  --output probe_nav_llm/assets/scan_policy.npz --seed 42 --episodes 40000
cd ../..
colcon build --packages-select probe_nav_llm
```

With seed 42, training used 96 region/body/start cases. On 60 fresh cases
from the same six regions and two meshes, mean approach plus surface travel
was 225.9 mm for cloning and 208.6 mm after Q-learning. The metric excludes
vertical lowering and retraction. Coverage of all three rows is enforced by
the available actions.

## 1. Prerequisites

- Ubuntu 22.04 + ROS2 Humble
- (Optional, for the LLM parser variant) `pip install gemini`

## 2. Get the package into a workspace

```bash
mkdir -p ~/ros2_ws/src
cp -r probe_nav_llm ~/ros2_ws/src/
cd ~/ros2_ws
rosdep install --from-paths src --ignore-src -r -y
colcon build --packages-select probe_nav_llm
source install/setup.bash
```

## 3. Run the full pipeline

```bash
ros2 launch probe_nav_llm probe_nav.launch.py
```

This starts:
- `language_parser_node` — rule-based NL → target pose
- `probe_controller_node` — moves the simulated probe toward the target
- `trajectory_visualizer_node` — RViz markers + OpenCV top-down view
- a static `world → torso_link` TF publisher

In a second terminal, open RViz2 (load `config/rviz_config.rviz`, or add
displays manually: TF, Marker on `/probe/marker` and
`/probe/trajectory_marker`, Image on `/probe/view`):

```bash
rviz2 -d ~/ros2_ws/src/probe_nav_llm/config/rviz_config.rviz
```

## 4. Send commands

```bash
ros2 run probe_nav_llm send_command "scan the liver"
ros2 run probe_nav_llm send_command "move slightly left"
ros2 run probe_nav_llm send_command "go to the right kidney"
ros2 run probe_nav_llm send_command "go home"
```

Or run it interactively (keeps prompting for input):

```bash
ros2 run probe_nav_llm send_command
```

You can also publish directly without the helper script:

```bash
ros2 topic pub -1 /scan_command std_msgs/String "data: 'scan the heart'"
```

Watch progress on the feedback topic:

```bash
ros2 topic echo /probe/feedback
```

## 5. Supported regions (config/regions.yaml)

`home`, `abdomen`, `liver`, `right_kidney`, `left_kidney`, `heart`, `bladder` —
plus loose synonyms (`belly`/`stomach` → abdomen, `kidney` → right_kidney,
`cardiac` → heart, etc.) and directional modifiers (`left`/`right`/`up`/
`down`/`forward`/`back`, with intensity words `slightly` / `a lot`).
Add more regions by editing the YAML — no code changes needed.

## 6. Optional: LLM-backed parsing (the VLA exploration piece)

`llm_language_parser_node.py` swaps the rule-based parser for a Gemini API
call that interprets more compositional/flexible phrasing (e.g. "angle
toward the patient's left side and press in a touch more") into the same
structured `{region, dx, dy, dz}` action, which then drives the identical
controller and visualizer — i.e. the language-understanding layer is
decoupled from the action layer, which is the core idea behind
Vision-Language-Action models applied to robotic ultrasonography.

```bash
export GOOGLE_API_KEY=your_key_here
pip install google-generativeai
ros2 launch probe_nav_llm probe_nav.launch.py use_llm_parser:=true
```

A real VLA extension would additionally condition on live ultrasound image
frames (closing the loop from "vision" as well as language), e.g. by
feeding `/probe/view` (or simulated B-mode frames) alongside the text into
a vision-language model and predicting corrective offsets — that's a
natural next milestone once this rule-based/LLM-text version is working
end-to-end.

## 7. Further goals for this project:
1. using moveit lib and a simulating robotic arm representing actually robot in gazebo
2. code responsible for pressure senstivity of the probe.
3. adding movement constraints for patient safety.
4. implementing on harware (this can be 3d printed prototype setup or may be real one if get appointed as jrf at iit mandi).
   
## 8. Repo layout

```
probe_nav_llm/
├── package.xml
├── setup.py / setup.cfg
├── resource/probe_nav_llm
├── probe_nav_llm/
│   ├── language_parser_node.py       # rule-based NLU
│   ├── llm_language_parser_node.py   # optional Claude-backed NLU
│   ├── probe_controller_node.py      # motion + TF + marker
│   ├── trajectory_visualizer_node.py # RViz line + OpenCV view
│   └── send_command.py               # CLI test publisher
├── launch/probe_nav.launch.py
└── config/
    ├── regions.yaml
    └── rviz_config.rviz
```
