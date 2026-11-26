import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'milestone4'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='harpreet',
    maintainer_email='hs3732065@gmail.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'disparity_navigation_improved = milestone4.disparity_navigation_improved:main',
            'dynamic_safety = milestone4.dynamic_safety:main',
            'gap_follow_node = milestone4.gap_follow_node:main',
            'safety_node = milestone4.safety_node:main',
            'safety_node_dynamic = milestone4.safety_node_dynamic:main',
            'vision_node = milestone4.vision_node:main',
            'lap_counter_node = milestone4.lap_counter_node:main',
        ],
    },
)
