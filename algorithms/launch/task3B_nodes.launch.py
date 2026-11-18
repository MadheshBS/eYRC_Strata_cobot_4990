#!/usr/bin/env python3

# Team ID:          4990
# Author List:      Madhesh B S
# Filename:         task3B.launch.py
# Functions:        generate_launch_description


################### IMPORT MODULES #######################

from launch import LaunchDescription
from launch_ros.actions import Node


##################### FUNCTION DEFINITION #####################

def generate_launch_description():
    '''
    Description:    Builds the launch description holding the four Task 3B nodes.

    Args:

    Returns:
        launch_description  (LaunchDescription):   The four nodes, started together
    '''

    # the executable names are the installed script names, as used with `ros2 run algorithms`
    node_names = [
        'task3B_perception.py',
        'task3B_manipulation.py',
        'task3B_planning.py',
        'task3B_navigation.py',
    ]

    nodes = [
        Node(
            package='algorithms',
            executable=name,
            name=name.replace('.py', '') + '_launch',   # avoids clashing with the node names set inside the scripts
            output='screen',                            # show each node's log (and let cv2 windows open)
            emulate_tty=True,                           # keep the log colours and unbuffered output
        )
        for name in node_names
    ]

    return LaunchDescription(nodes)