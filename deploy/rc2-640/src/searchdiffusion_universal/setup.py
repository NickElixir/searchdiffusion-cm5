from setuptools import setup

name = 'searchdiffusion_universal'
setup(
    name=name,
    version='0.2.0',
    packages=[name],
    package_data={name: ['data/*.json', 'data/*.npz']},
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + name]),
        ('share/' + name, ['package.xml', 'README.md', 'requirements.txt']),
    ],
    install_requires=['setuptools'],
    zip_safe=False,
    maintainer='SearchDiffusion',
    maintainer_email='dev@example.com',
    description='ROS 2 RC2 multi-instance OV-DEIM-M and DINOv2 RGB perception',
    license='AGPL-3.0-only',
    entry_points={'console_scripts': ['detector = searchdiffusion_universal.node:main', 'detector_640 = searchdiffusion_universal.orin:main']},
)
