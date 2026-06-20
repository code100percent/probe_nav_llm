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

<img width="1920" height="1080" alt="Screenshot from 2026-06-20 23-08-42" src="https://github.com/user-attachments/assets/c03967d4-8302-4a19-96e5-7bf47a9d5e37" />


[Screencast from 06-20-2026 11:07:27 PM.webm](https://github.com/user-attachments/assets/b57cdc72-fb8d-4d1d-b853-ef878d8162e5)



## 1. Prerequisites

- Ubuntu 22.04 + ROS2 Humble (or any ROS2 distro with `rclpy`, `tf2_ros`,
  `cv_bridge`, `visualization_msgs`)
- Python packages: `pyyaml`, `opencv-python` (usually already present via
  `python3-opencv` on a ROS2 install)
- (Optional, for the LLM parser variant) `pip install anthropic` and an
  `ANTHROPIC_API_KEY` environment variable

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

## 7. Where to extend toward real hardware

- Replace the linear-interpolation step in `probe_controller_node.py` with
  a MoveIt2 action client / Cartesian planner call to drive a real
  manipulator.
- Replace the OpenCV phantom rendering with a real or simulated B-mode
  ultrasound feed (e.g. a Gazebo plugin or recorded clips) on `/probe/view`.
- Add force/contact feedback topics and a safety supervisor node that can
  halt motion — required before any contact with tissue, real or simulated
  with haptics.

**Note:** this is a simulation-only research/portfolio prototype. It has no
contact-force sensing, collision checking, or clinical safety
certification, and should not be adapted to drive a robot in contact with
a real patient without a great deal of additional safety engineering and
regulatory review.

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
