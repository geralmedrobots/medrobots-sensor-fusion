
from setuptools import find_packages, setup

package_name = 'reeman_ros2_bridge'

setup(
    name=package_name,
    version='0.1.0',

    packages=find_packages(exclude=['test']),

    data_files=[
        (
            'share/ament_index/resource_index/packages',
            ['resource/' + package_name]
        ),
        (
            'share/' + package_name,
            ['package.xml']
        ),
    ],

    install_requires=['setuptools', 'requests'],
    zip_safe=True,
    extras_require={
        'test': ['pytest'],
    },

    maintainer='MedRobots',
    maintainer_email='geral@medrobots.pt',

    description=(
        'REEMAN HTTP API to ROS 2 sensor bridge'
    ),

    license='Proprietary',

    entry_points={
        'console_scripts': [
            'reeman_map_bridge = reeman_ros2_bridge.reeman_map_bridge:main',

            'reeman_bridge = '
            'reeman_ros2_bridge.reeman_bridge:main',
        ],
    },
)
