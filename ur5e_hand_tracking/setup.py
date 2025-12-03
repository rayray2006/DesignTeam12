from setuptools import find_packages, setup

package_name = 'ur5e_hand_tracking'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='msiauw2',
    maintainer_email='msiauw2@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
    'console_scripts': [
        'hand_tracking_native = ur5e_hand_tracking.hand_tracking_ur5e_native:main',
        'move = ur5e_hand_tracking.move:main',
    ],
},
)
