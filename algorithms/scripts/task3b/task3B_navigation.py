#!/usr/bin/env python3


'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  This script should be used to implement Task 3A of StrataCobot (SC) Theme (eYRC 2026-27).
*
*  This software is made available on an "AS IS WHERE IS BASIS".
*  Licensee/end user indemnifies and will keep e-Yantra indemnified from
*  any and all claim(s) that emanate from the use of the Software or
*  breach of the terms of this agreement.
*
*****************************************************************************************
'''

# Team ID:          4990
# Author List:		Madhesh B S, Jeya Surya K, Nithishkumar J, Abdiel Zion S
# Filename:		    task3A_navigation.py
# Functions:
#                   wrap_angle, clamp, yaw_from_quaternion, main
# Nodes:
#			        Publishing Topics  - [ /cmd_vel ]
#                   Subscribing Topics - [ /ebot_path, /odom ]


################### IMPORT MODULES #######################

import rclpy
import sys
import math
import time
import numpy as np
from rclpy.node import Node
from rclpy.qos import QoSProfile, HistoryPolicy, ReliabilityPolicy, DurabilityPolicy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry, Path


##################### TASK CONSTANTS #######################

path_topic = '/ebot_path'               # path from the planner, latched
odom_topic = '/odom'
cmd_topic = '/cmd_vel'

max_linear_mps = 0.5                    # /cmd_vel clips anything above this
max_angular_rps = 1.0

cruise_speed_mps = 0.40                 # normal speed, forward or reverse
min_speed_mps = 0.06                    # slowest speed while still moving
look_ahead_m = 0.50                     # how far along the path the rover aims
turn_gain = 1.8                         # heading error (rad) to turn command (rad/s)
min_turn_cmd_rps = 0.35                 # smallest turn command that gets the wheels sliding (see Turn rate and slip in the manual)
spin_start_rad = 0.60                   # heading error above which the rover stops and turns on the spot
spin_stop_rad = 0.25                    # the error has to come under this before it drives again

stop_distance_m = 0.06                  # this close to the last pose the rover stops and squares up
fallback_distance_m = 0.12              # if the path is used up and the rover is this close, it stops anyway
final_yaw_tol_rad = 0.04                # final heading error accepted (the task allows 0.15)
final_turn_gain = 1.5                   # final heading error (rad) to turn command (rad/s)
final_max_turn_rps = 0.8                # cap on the final turn command

segment_window = 12                     # how many segments past the last one the closest point is searched


##################### FUNCTION DEFINITIONS #####################

def wrap_angle(angle):
    '''
    Description:    Wraps an angle into the range -pi to pi.

    Args:
        angle       (float):        Angle in radians

    Returns:
        wrapped     (float):        The same angle between -pi and pi
    '''

    return math.atan2(math.sin(angle), math.cos(angle))


def clamp(value, low, high):
    '''
    Description:    Limits a value to the range low to high.

    Args:
        value       (float):    Number to limit
        low         (float):    Smallest value allowed
        high        (float):    Largest value allowed

    Returns:
        limited     (float):    The value, held between low and high
    '''

    return max(low, min(high, value))


def yaw_from_quaternion(quaternion):
    '''
    Description:    Heading angle about z from a quaternion.

    Args:
        quaternion  (Quaternion):   Orientation

    Returns:
        yaw         (float):        Heading in radians
    '''

    return math.atan2(2.0 * (quaternion.w * quaternion.z + quaternion.x * quaternion.y),
                      1.0 - 2.0 * (quaternion.y * quaternion.y + quaternion.z * quaternion.z))


##################### CLASS DEFINITION #####################

class ebot_nav(Node):
    '''
    ___CLASS___

    Description:    Class which drives the eBot along each path published on /ebot_path
                    and stops on its last pose, facing the way that pose says. It follows
                    the path as given and does not steer round anything itself. The planner
                    decides when each path appears, so the eBot waits beside the arm simply
                    because no new path has been published yet.
    '''

    def __init__(self):
        '''
        Description:    Initialization of class ebot_nav
        '''

        super().__init__(                                                               # registering node
            'ebot_nav_node',
            parameter_overrides=[rclpy.parameter.Parameter(
                'use_sim_time', rclpy.Parameter.Type.BOOL, True)])

        ############ Topic SUBSCRIPTIONS ############

        # the planner publishes each path once and holds it, so this needs TRANSIENT_LOCAL
        latched_qos = QoSProfile(
            depth=1,
            history=HistoryPolicy.KEEP_LAST,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL)

        self.path_sub = self.create_subscription(Path, path_topic, self.pathcb, latched_qos)
        self.odom_sub = self.create_subscription(Odometry, odom_topic, self.odomcb, 10)

        ############ Topic PUBLISHERS ############

        self.cmd_pub = self.create_publisher(Twist, cmd_topic, 10)                      # the eBot drives on what is published here

        ############ Constructor VARIABLES/OBJECTS ############

        control_rate = 0.05                                                             # rate of time to run one control cycle (seconds)
        self.timer = self.create_timer(control_rate, self.process_navigation)           # creating a timer based function which gets called on every 0.05 seconds (as defined by 'control_rate' variable)

        self.odom = None                                                                # (x, y, yaw) of the base (from odomcb())

        self.path_key = None                                                            # identifies the path being followed, so a repeat delivery is ignored (from pathcb())
        self.points = None                                                              # N x 2 array of the points of the path (from pathcb())
        self.arc = None                                                                 # distance along the path to each point (from pathcb())
        self.end_yaw = 0.0                                                              # heading the last pose asks for (from pathcb())

        self.mode = 'IDLE'                                                              # IDLE, TRACK, FINAL or DONE
        self.segment = 0                                                                # segment of the path the rover is on
        self.spinning = False                                                           # True while turning on the spot
        self.deviation = 0.0                                                            # distance from the rover to the path right now (from closest_on_path())
        self.max_deviation = 0.0                                                        # largest distance from the path so far on this path (the task allows 0.5 m)
        self.direction = None                                                           # 1 drives forward, -1 drives in reverse, chosen once per path (from navigate())
        self.path_sim_time = 0.0                                                        # simulation time when the path arrived, for the speed log (from pathcb())
        self.path_wall_time = 0.0                                                       # wall clock time when the path arrived, for the speed log (from pathcb())

    def pathcb(self, data):
        '''
        Description:    Callback function for the path topic. Starts following a new path.

        Args:
            data        (Path):     The path, as a sequence of poses

        Returns:
        '''

        if len(data.poses) < 2:
            return

        key = (data.header.stamp.sec, data.header.stamp.nanosec, len(data.poses))
        if key == self.path_key:
            return                                                                      # same path delivered again

        points = np.array([[pose.pose.position.x, pose.pose.position.y] for pose in data.poses])
        segment_lengths = np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))

        self.points = points
        self.arc = np.concatenate(([0.0], np.cumsum(segment_lengths)))
        self.end_yaw = yaw_from_quaternion(data.poses[-1].pose.orientation)
        self.path_key = key
        self.segment = 0
        self.spinning = False
        self.max_deviation = 0.0
        self.direction = None
        self.path_sim_time = self.get_clock().now().nanoseconds / 1e9
        self.path_wall_time = time.monotonic()
        self.mode = 'TRACK'

        self.get_logger().info(
            f'New path: {len(points)} poses, {self.arc[-1]:.2f} m, ends facing {self.end_yaw:.2f} rad')

    def odomcb(self, data):
        '''
        Description:    Callback function for the odometry topic. Stores the position and
                        heading of the base.

        Args:
            data        (Odometry):     Pose and velocity of the base

        Returns:
        '''

        position = data.pose.pose.position
        self.odom = (position.x, position.y, yaw_from_quaternion(data.pose.pose.orientation))

    def stop(self):
        '''
        Description:    Publishes a zero velocity. The rover keeps its last command until it
                        gets another one, so this is the only way to stop it.

        Args:

        Returns:
        '''

        self.cmd_pub.publish(Twist())

    def closest_on_path(self, x, y):
        '''
        Description:    Finds the closest point on the path to the rover. It only searches
                        forward from the segment the rover was last on, so the progress
                        cannot jump back or across to a far part of the path.

        Args:
            x           (float):    Rover x
            y           (float):    Rover y

        Returns:
            arc_length  (float):    Distance along the path of the closest point
        '''

        best_distance = float('inf')
        best_arc = self.arc[self.segment]
        best_segment = self.segment
        last_segment = len(self.points) - 2

        for index in range(self.segment, min(last_segment, self.segment + segment_window) + 1):
            segment_start = self.points[index]
            segment_vector = self.points[index + 1] - segment_start
            length_squared = float(segment_vector @ segment_vector)
            if length_squared < 1e-12:
                fraction = 0.0
            else:
                fraction = clamp(float((np.array([x, y]) - segment_start) @ segment_vector) / length_squared, 0.0, 1.0)
            foot = segment_start + fraction * segment_vector
            distance = math.hypot(x - foot[0], y - foot[1])
            if distance < best_distance:
                best_distance = distance
                best_segment = index
                best_arc = self.arc[index] + fraction * math.sqrt(length_squared)

        self.segment = best_segment
        self.deviation = best_distance
        return float(best_arc)

    def process_navigation(self):
        '''
        Description:    Timer function used to drive the eBot along the path. Any error is
                        caught here so the rover is stopped instead of left rolling.

        Args:

        Returns:
        '''

        try:
            self.navigate()
        except Exception as error:
            self.get_logger().error(f'Navigation error: {error}')
            self.stop()

    def navigate(self):
        '''
        Description:    One control cycle. Chases a point a little way along the path, and
                        at the end squares up to the heading of the last pose using /odom.

        Args:

        Returns:
        '''

        if self.odom is None or self.mode == 'IDLE':
            return

        if self.mode == 'DONE':
            self.stop()
            return

        x, y, yaw = self.odom
        command = Twist()

        ############ Final: stand on the last pose, facing the right way ############

        if self.mode == 'FINAL':
            error = wrap_angle(self.end_yaw - yaw)
            if abs(error) < final_yaw_tol_rad:
                self.stop()
                self.mode = 'DONE'
                sim_seconds = self.get_clock().now().nanoseconds / 1e9 - self.path_sim_time
                wall_seconds = max(time.monotonic() - self.path_wall_time, 1e-3)
                self.get_logger().info(
                    f'Path finished. Stopped. Largest distance from the path: {self.max_deviation:.3f} m '
                    f'(the task allows 0.5 m)')
                self.get_logger().info(
                    f'Took {sim_seconds:.1f} s of simulation time, {wall_seconds:.1f} s on the wall clock: '
                    f'real-time factor {sim_seconds / wall_seconds:.2f}, '
                    f'average speed {self.arc[-1] / max(sim_seconds, 1e-3):.2f} m/s in simulation time')
                return

            # skid steer slip eats about a third of a turn, so the heading is closed on /odom instead of timed
            turn = clamp(final_turn_gain * abs(error), min_turn_cmd_rps, final_max_turn_rps)
            command.angular.z = math.copysign(turn, error)
            self.cmd_pub.publish(command)
            return

        ############ Track: chase a point a little way along the path ############

        end_x, end_y = self.points[-1]
        distance_to_end = math.hypot(end_x - x, end_y - y)

        progress = self.closest_on_path(x, y)
        self.max_deviation = max(self.max_deviation, self.deviation)
        used_up = progress >= self.arc[-1] - 0.02

        if distance_to_end < stop_distance_m or (used_up and distance_to_end < fallback_distance_m):
            self.stop()
            self.mode = 'FINAL'
            self.spinning = False
            return

        target_arc = min(progress + look_ahead_m, self.arc[-1])
        target_x = float(np.interp(target_arc, self.arc, self.points[:, 0]))
        target_y = float(np.interp(target_arc, self.arc, self.points[:, 1]))

        # forward or reverse is chosen once per path: if the path starts more than a quarter turn
        # away from where the rover faces, it backs along the path instead of turning round
        bearing = math.atan2(target_y - y, target_x - x)
        if self.direction is None:
            self.direction = -1.0 if abs(wrap_angle(bearing - yaw)) > 0.5 * math.pi else 1.0
            self.get_logger().info('Driving ' + ('in reverse' if self.direction < 0 else 'forward'))

        # in reverse the back leads, so the heading that has to line up with the path is the
        # heading of the rover turned half a circle
        facing = yaw if self.direction > 0 else wrap_angle(yaw + math.pi)
        heading_error = wrap_angle(bearing - facing)

        # turn on the spot when badly misaligned. The two thresholds stop it flipping back and forth at the edge
        if self.spinning:
            if abs(heading_error) < spin_stop_rad:
                self.spinning = False
        elif abs(heading_error) > spin_start_rad:
            self.spinning = True

        if self.spinning:
            turn = clamp(turn_gain * abs(heading_error), min_turn_cmd_rps, max_angular_rps)
            command.angular.z = math.copysign(turn, heading_error)
        else:
            aligned_factor = max(0.0, math.cos(heading_error)) ** 2
            speed = cruise_speed_mps * aligned_factor
            speed = min(speed, max(min_speed_mps, 0.8 * distance_to_end))               # ease off near the end
            speed = max(speed, min_speed_mps)
            command.linear.x = self.direction * clamp(speed, 0.0, max_linear_mps)
            command.angular.z = clamp(turn_gain * heading_error, -max_angular_rps, max_angular_rps)

        self.cmd_pub.publish(command)


##################### FUNCTION DEFINITION #####################

def main():
    '''
    Description:    Main function which creates a ROS node and spins around for the
                    ebot_nav class to perform its task
    '''

    rclpy.init(args=sys.argv)                                       # initialisation

    ebot_nav_class = ebot_nav()                                     # creating a new object for class 'ebot_nav'
    ebot_nav_class.get_logger().info('Node created: eBot navigation process')

    try:
        rclpy.spin(ebot_nav_class)                                  # spinning on the object to make it alive in ROS 2 DDS
    except KeyboardInterrupt:
        pass
    finally:
        try:
            ebot_nav_class.stop()                                   # do not leave the rover rolling after the node ends
        except Exception:
            pass                                                    # the context may already be shut down by Ctrl+C
        ebot_nav_class.destroy_node()                               # destroy node after spin ends
        if rclpy.ok():
            rclpy.shutdown()                                        # shutdown process


if __name__ == '__main__':

    main()