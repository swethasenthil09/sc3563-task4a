from glob import glob
from setuptools import find_packages, setup

package_name = "ores4A"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Team 3563",
    maintainer_email="swethasenthil09@users.noreply.github.com",
    description="Task 4A real-camera ore perception",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "ores_node = ores4A.ores_node:main",
        ],
    },
)
