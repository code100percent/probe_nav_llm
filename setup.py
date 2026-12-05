import os
from glob import glob
from setuptools import setup

package_name = 'probe_nav_llm'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    package_data={package_name: ['assets/*']},
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'scenes'), glob('scenes/*.py')),
        (os.path.join('share', package_name, 'meshes'), glob('meshes/*.stl')),
        (os.path.join('share', package_name, 'config'), glob('config/*')),
    ],
    install_requires=['setuptools', 'pyyaml'],
    zip_safe=False,
    maintainer='you',
    maintainer_email='you@example.com',
    description='Language-guided autonomous probe navigation simulation (ROS2)',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'camera_controls = probe_nav_llm.camera_controls:main',
            'perception_node = probe_nav_llm.perception:main',
            'maximize_rviz = probe_nav_llm.maximize_rviz:main',
            'sofa_bridge = probe_nav_llm.sofa_bridge:main',
            'language_parser_node = probe_nav_llm.language_parser_node:main',
            'ollama_parser = probe_nav_llm.ollama_parser:main',
            'llm_language_parser_node = probe_nav_llm.llm_language_parser_node:main',
            'probe_controller_node = probe_nav_llm.probe_controller_node:main',
            'trajectory_visualizer_node = probe_nav_llm.trajectory_visualizer_node:main',
            'send_command = probe_nav_llm.send_command:main',
        ],
    },
)
