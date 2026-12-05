"""Interactive pose offsets for the simulated RGB-D camera."""
import sys

import rclpy
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import QApplication, QGridLayout, QLabel, QPushButton, QSlider, QWidget
from std_msgs.msg import Float64MultiArray

from probe_nav_llm.camera_config import camera_defaults
from probe_nav_llm.depth_camera import LIMITS


def main(args=None):
    defaults = camera_defaults()
    rclpy.init(args=args)
    node = rclpy.create_node('rgbd_camera_controls')
    publisher = node.create_publisher(Float64MultiArray, '/rgbd_camera/offsets', 1)
    app = QApplication(sys.argv[:1])
    window = QWidget()
    window.setWindowTitle('RGB-D camera pose')
    layout = QGridLayout(window)
    sliders = []
    debounce = QTimer(window)
    debounce.setSingleShot(True)

    def publish():
        if publisher.get_subscription_count():
            publisher.publish(Float64MultiArray(data=[float(s.value()) for s in sliders]))
        else:
            debounce.start(250)

    debounce.timeout.connect(publish)
    for row, (name, limit) in enumerate(zip(('Left / right', 'Feet / head', 'Down / up',
                                              'Roll', 'Pitch', 'Yaw'), LIMITS)):
        unit = ' cm' if row < 3 else '°'
        slider = QSlider(Qt.Horizontal)
        slider.setRange(-limit, limit)
        slider.setMinimumWidth(230)
        slider.setValue(defaults[row])
        value = QLabel(f"{defaults[row]:+d}{unit}")
        value.setMinimumWidth(60)
        slider.valueChanged.connect(lambda n, label=value, suffix=unit: label.setText(f'{n:+d}{suffix}'))
        slider.valueChanged.connect(lambda _: debounce.start(100))
        layout.addWidget(QLabel(name), row, 0)
        layout.addWidget(slider, row, 1)
        layout.addWidget(value, row, 2)
        sliders.append(slider)
    reset = QPushButton('Reset to default pose')
    def reset_pose():
        for slider, default in zip(sliders, defaults):
            slider.setValue(default)
        debounce.start(0)
    reset.clicked.connect(reset_pose)
    layout.addWidget(reset, len(sliders), 1)
    shutdown = QTimer(window)
    shutdown.timeout.connect(lambda: None if rclpy.ok() else app.quit())
    shutdown.start(200)
    window.show()
    try:
        app.exec_()
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
