from setuptools import find_packages, setup


setup(
    name="searchdiffusion_camera",
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/searchdiffusion_camera"]),
        ("share/searchdiffusion_camera", ["package.xml"]),
        ("share/searchdiffusion_camera/config", ["config/camera.yaml", "config/camera_30fps.yaml"]),
        ("share/searchdiffusion_camera/launch", ["launch/camera.launch.py"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    entry_points={"console_scripts": [
        "camera_node = searchdiffusion_camera.node:main",
        "stream_probe = searchdiffusion_camera.probe:main",
    ]},
)
