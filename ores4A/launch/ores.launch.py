from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(
            package="ores4A",
            executable="ores_node",
            name="task4a_perception",
            output="screen",
            parameters=[{"use_sim_time": False}],
        )
    ])
