from setuptools import setup

package_name = 'lab4'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='your_name',
    maintainer_email='your@email.com',
    description='ROS2 package',
    license='TODO',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'hand_pose_target = lab4.hand_pose_target:main',
            'print_hand_coords = lab4.print_hand_coords:main',
        ],
    },
)
