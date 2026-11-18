#!/usr/bin/env python3


'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  This script should be used to implement Task 1C of StrataCobot (SC) Theme (eYRC 2026-27).
*
*  This software is made available on an "AS IS WHERE IS BASIS".
*  Licensee/end user indemnifies and will keep e-Yantra indemnified from
*  any and all claim(s) that emanate from the use of the Software or
*  breach of the terms of this agreement.
*
*****************************************************************************************
'''

# Team ID:          4990
# Author List:		Madhesh B S
# Filename:		    path_follower.py
# Functions:        wrap, clamp, main	        
# Nodes:
#			        Publishing Topics  - [ /cmd_vel ]
#                   Subscribing Topics - [ /ebot_path, /map, /odom, /scan, /tf, /tf_static ]


################### IMPORT MODULES #######################

import rclpy
import sys
import math
import numpy as np
from rclpy.node import Node
from rclpy.qos import QoSProfile, HistoryPolicy, ReliabilityPolicy, DurabilityPolicy
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry, Path, OccupancyGrid
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformListener


##################### TASK CONSTANTS #######################

path_topic = '/ebot_path'               # route, latched
map_topic = '/map'                      # rock layout, latched
odom_topic = '/odom'
scan_topic = '/scan'
cmd_topic = '/cmd_vel'

max_linear_mps = 0.5                    # what /cmd_vel accepts, anything more is clipped
max_angular_rps = 1.0

cruise_speed_mps = 0.30                 # normal forward speed
min_speed_mps = 0.08                    # slowest forward speed while still moving
turn_gain = 1.6                         # heading error (rad) to turn command (rad/s)
min_turn_cmd_rps = 0.35                 # smallest turn command that gets the wheels sliding
spin_in_place_rad = 0.8                 # heading error above which the rover stops and rotates

reach_tolerance_m = 0.25                # waypoint counts as reached inside this (bonus needs < 0.3)
pass_tolerance_m = 0.45                 # fallback: close enough to score if we got this near...
pass_recede_m = 0.12                    # ...and have since moved away by this much

front_extent_m = 0.31                   # centre of base to the front bumper
corridor_half_width_m = 0.32            # strip either side of a heading that must be rock free
look_ahead_m = 1.0                      # how far past the bumper a heading must be clear
danger_gap_m = 0.25                     # nearer than this to a rock, rotate away instead of driving

candidate_max_deg = 75                  # headings tried, either side of straight ahead
candidate_step_deg = 5
goal_weight = 1.0                       # cost of pointing away from the waypoint
smooth_weight = 0.3                     # cost of changing heading from the last cycle
map_weight = 0.5                        # cost of a heading that runs into a rock on /map
map_inflate_m = 0.28                    # rocks on /map are treated as this much bigger
map_sample_distances_m = (0.3, 0.6, 0.9, 1.2)       # points checked along each heading on /map


##################### CLASS DEFINITION #######################

class ebot_nav(Node):
    '''
    ___CLASS___

    Description:    Class which drives the eBot along the route published on /ebot_path,
                    through all its waypoints in order, steering round rocks on the way.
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

        # the route and the map are published once and held, so these need TRANSIENT_LOCAL
        latched_qos = QoSProfile(
            depth=1,
            history=HistoryPolicy.KEEP_LAST,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL)

        self.path_sub = self.create_subscription(Path, path_topic, self.pathcb, latched_qos)
        self.map_sub = self.create_subscription(OccupancyGrid, map_topic, self.mapcb, latched_qos)
        self.odom_sub = self.create_subscription(Odometry, odom_topic, self.odomcb, 10)
        self.scan_sub = self.create_subscription(LaserScan, scan_topic, self.scancb, qos_profile_sensor_data)

        ############ Topic PUBLISHERS ############

        self.cmd_pub = self.create_publisher(Twist, cmd_topic, 10)                      # the eBot drives on what you publish here

        ############ Constructor VARIABLES/OBJECTS ############

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)                      # used to find where the lidar is mounted

        control_rate = 0.05                                                             # rate of time to run one control cycle (seconds)
        self.timer = self.create_timer(control_rate, self.process_navigation)           # creating a timer based function which gets called on every 0.05 seconds (as defined by 'control_rate' variable)

        self.route = None                                                               # list of (x, y) waypoints (from pathcb())
        self.odom = None                                                                # (x, y, yaw) of the base (from odomcb())
        self.scan = None                                                                # (angles, ranges) of the valid lidar returns (from scancb())
        self.scan_frame = None                                                          # frame the scan is measured in (from scancb())
        self.laser_pose = None                                                          # (x, y, yaw) of the lidar on the base (from /tf)

        self.map_distance = None                                                        # distance in metres from each cell to the nearest rock (from mapcb())
        self.map_origin = (0.0, 0.0)
        self.map_resolution = 0.05

        self.waypoint_index = 0                                                         # waypoint currently being driven to
        self.closest_distance = float('inf')                                            # closest the rover has got to that waypoint
        self.previous_heading = 0.0                                                     # heading chosen on the last cycle
        self.route_done = False

        self.candidate_angles = np.radians(
            np.arange(-candidate_max_deg, candidate_max_deg + 1, candidate_step_deg))   # headings tried each cycle, relative to the base
        self.candidate_cos = np.cos(self.candidate_angles)[:, None]
        self.candidate_sin = np.sin(self.candidate_angles)[:, None]

    def pathcb(self, data):
        '''
        Description:    Callback function for the route topic. Stores the waypoints the eBot
                        has to drive.

        Args:
            data        (Path):     The route, as a sequence of poses

        Returns:
        '''

        # only the first route is kept, a replacement mid run would reset the progress
        if self.route is not None:
            return

        self.route = [(pose.pose.position.x, pose.pose.position.y) for pose in data.poses]
        self.get_logger().info(
            f'Route received: {len(self.route)} waypoints in frame "{data.header.frame_id}"')

    def mapcb(self, data):
        '''
        Description:    Callback function for the occupancy grid. Turns it into a grid of
                        distances to the nearest rock.

        Args:
            data        (OccupancyGrid):    The rock layout

        Returns:
        '''

        if self.map_distance is not None:
            return

        height = data.info.height
        width = data.info.width
        resolution = data.info.resolution
        occupied = np.asarray(data.data, dtype=np.int16).reshape(height, width) >= 50   # row major, 100 is a rock, -1 is unknown

        if not occupied.any():
            distance = np.full((height, width), 10.0)
        else:
            try:
                from scipy.ndimage import distance_transform_edt
                distance = distance_transform_edt(~occupied) * resolution
            except ImportError:
                distance = self.inflate_without_scipy(occupied, resolution)

        self.map_distance = distance
        self.map_resolution = resolution
        self.map_origin = (data.info.origin.position.x, data.info.origin.position.y)
        self.get_logger().info(f'Map received: {width} x {height} cells at {resolution:.3f} m/cell')

    def odomcb(self, data):
        '''
        Description:    Callback function for the odometry topic. Stores the position and
                        heading of the base.

        Args:
            data        (Odometry):     Pose and velocity of the base

        Returns:
        '''

        position = data.pose.pose.position
        q = data.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))

        self.odom = (position.x, position.y, yaw)

    def scancb(self, data):
        '''
        Description:    Callback function for the lidar topic. Stores the angle and range of
                        every ray that actually measured something.

        Args:
            data        (LaserScan):    One lidar sweep

        Returns:
        '''

        ranges = np.asarray(data.ranges, dtype=float)
        angles = data.angle_min + np.arange(ranges.size) * data.angle_increment         # 0 is straight ahead

        # inf and anything outside range_min..range_max is not a measurement
        valid = np.isfinite(ranges) & (ranges >= data.range_min) & (ranges <= data.range_max)

        self.scan = (angles[valid], ranges[valid])
        self.scan_frame = data.header.frame_id

    def inflate_without_scipy(self, occupied, resolution):
        '''
        Description:    Fallback for when scipy is not installed. Cells within the inflation
                        radius of a rock get 0.0, every other cell gets 10.0.

        Args:
            occupied    (ndarray):  True where the map has a rock
            resolution  (float):    Size of one map cell in metres

        Returns:
            distance    (ndarray):  Pseudo distance grid, same shape as occupied
        '''

        height, width = occupied.shape
        radius = min(int(math.ceil(map_inflate_m / resolution)), 15)
        inflated = occupied.copy()

        # shift the rock cells around by every offset inside the radius and merge them
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if dx * dx + dy * dy > radius * radius:
                    continue
                inflated[max(0, dy):height + min(0, dy), max(0, dx):width + min(0, dx)] |= \
                    occupied[max(0, -dy):height - max(0, dy), max(0, -dx):width - max(0, dx)]

        return np.where(inflated, 0.0, 10.0)

    def update_laser_pose(self):
        '''
        Description:    Looks up where the lidar is mounted on the base. /tf_static can show
                        up after this node starts, so it is retried until it works.

        Args:

        Returns:
            found       (bool):     True once the mounting is known
        '''

        if self.scan_frame is None:
            return False

        try:
            transform = self.tf_buffer.lookup_transform('base_footprint', self.scan_frame, rclpy.time.Time())
        except Exception:
            return False

        q = transform.transform.rotation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.laser_pose = (transform.transform.translation.x, transform.transform.translation.y, yaw)

        self.get_logger().info(
            f'Lidar mounting: x={self.laser_pose[0]:.3f} y={self.laser_pose[1]:.3f} yaw={yaw:.3f}')
        return True

    def scan_points_base(self):
        '''
        Description:    Converts the valid lidar rays into points in the base frame, with x
                        forward, y to the left and the origin at the centre of the base.

        Args:

        Returns:
            points      (ndarray):  N x 2 array of (x, y) points
        '''

        angles, ranges = self.scan
        laser_x, laser_y, laser_yaw = self.laser_pose

        points_x = laser_x + ranges * np.cos(angles + laser_yaw)
        points_y = laser_y + ranges * np.sin(angles + laser_yaw)

        return np.column_stack((points_x, points_y))

    def map_hits(self, xs, ys):
        '''
        Description:    Checks which points, given in the map frame, lie inside a rock once
                        the rocks are inflated.

        Args:
            xs          (ndarray):  x coordinates of the points
            ys          (ndarray):  y coordinates of the points

        Returns:
            hit         (ndarray):  True where a point is inside an inflated rock
        '''

        hit = np.zeros(xs.shape, dtype=bool)
        if self.map_distance is None:
            return hit

        height, width = self.map_distance.shape
        cols = np.floor((xs - self.map_origin[0]) / self.map_resolution).astype(int)
        rows = np.floor((ys - self.map_origin[1]) / self.map_resolution).astype(int)

        # points off the grid are left as not hit
        inside = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
        hit[inside] = self.map_distance[rows[inside], cols[inside]] < map_inflate_m

        return hit

    def stop(self):
        '''
        Description:    Publishes a zero velocity. The rover holds its last command, so this
                        is the only way to stop it.

        Args:

        Returns:
        '''

        self.cmd_pub.publish(Twist())

    def process_navigation(self):
        '''
        Description:    Timer function used to drive the eBot along the route. Any error is
                        caught here so the rover is stopped rather than left rolling.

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
        Description:    One control cycle. Picks the target waypoint, finds a heading that
                        is clear of rocks and publishes the velocity command.

        Args:

        Returns:
        '''

        if self.route is None or self.odom is None or self.scan is None:
            return

        if self.route_done:
            self.stop()
            return

        if self.laser_pose is None and not self.update_laser_pose():
            self.get_logger().info('Waiting for the lidar transform...', throttle_duration_sec=2.0)
            self.stop()
            return

        x, y, yaw = self.odom

        ############ Waypoint bookkeeping ############

        target_x, target_y = self.route[self.waypoint_index]
        distance = math.hypot(target_x - x, target_y - y)                               # x and y only, map and odom differ just in height
        self.closest_distance = min(self.closest_distance, distance)

        reached = distance < reach_tolerance_m
        passed = (self.closest_distance < pass_tolerance_m
                  and distance > self.closest_distance + pass_recede_m)

        if reached or passed:
            self.get_logger().info(
                f'Waypoint {self.waypoint_index + 1}/{len(self.route)} done '
                f'(closest {self.closest_distance:.2f} m)')
            self.waypoint_index += 1
            self.closest_distance = float('inf')

            if self.waypoint_index >= len(self.route):
                self.route_done = True
                self.stop()
                self.get_logger().info('Route complete. Stopped.')
                return

            target_x, target_y = self.route[self.waypoint_index]
            distance = math.hypot(target_x - x, target_y - y)

        goal_bearing = float(wrap(math.atan2(target_y - y, target_x - x) - yaw))        # direction of the waypoint relative to the rover

        ############ How far is each heading clear ############

        look_distance = max(0.4, min(look_ahead_m, distance))                           # rocks past the waypoint do not matter
        points = self.scan_points_base()

        if points.shape[0] > 0:
            points_x = points[:, 0][None, :]
            points_y = points[:, 1][None, :]
            along = points_x * self.candidate_cos + points_y * self.candidate_sin       # how far along each heading a point is
            sideways = np.abs(-points_x * self.candidate_sin + points_y * self.candidate_cos)
            gap = along - front_extent_m                                                # measured from the bumper, not the centre
            blocked = (gap > 0.0) & (gap < look_distance) & (sideways < corridor_half_width_m)
            clearance = np.where(blocked, gap, look_distance).min(axis=1)
        else:
            clearance = np.full(self.candidate_angles.shape, look_distance)

        free = clearance >= look_distance - 1e-9

        ############ Pick a heading ############

        if free.any():
            # the lidar only sees ahead, /map also covers the sides and the last 0.2 m
            distances = np.asarray(map_sample_distances_m)[None, :]
            headings = yaw + self.candidate_angles[:, None]
            map_hit = self.map_hits(x + distances * np.cos(headings), y + distances * np.sin(headings))
            map_penalty = map_hit.mean(axis=1)

            cost = (goal_weight * np.abs(wrap(self.candidate_angles - goal_bearing))
                    + smooth_weight * np.abs(self.candidate_angles - self.previous_heading)
                    + map_weight * map_penalty)
            cost[~free] = np.inf

            best = int(np.argmin(cost))
            heading = float(self.candidate_angles[best])

            # if the waypoint direction itself is open, aim at it exactly
            if abs(wrap(heading - goal_bearing)) <= math.radians(candidate_step_deg):
                heading = goal_bearing
        else:
            best = int(np.argmax(clearance))
            heading = float(self.candidate_angles[best])

        gap_ahead = float(clearance[best])
        self.previous_heading = heading

        command = Twist()

        # nothing is clear, turn on the spot towards the more open side
        if gap_ahead < danger_gap_m:
            left_room = clearance[self.candidate_angles > 0].mean()
            right_room = clearance[self.candidate_angles < 0].mean()
            command.angular.z = 0.6 if left_room >= right_room else -0.6
            self.cmd_pub.publish(command)
            return

        ############ Velocity command ############

        turn = clamp(turn_gain * heading, -max_angular_rps, max_angular_rps)

        if abs(heading) > spin_in_place_rad:
            speed = 0.0
            turn = math.copysign(max(abs(turn), min_turn_cmd_rps), heading)
        else:
            clear_factor = clamp((gap_ahead - danger_gap_m) / max(look_distance - danger_gap_m, 1e-3), 0.3, 1.0)
            aligned_factor = max(0.0, math.cos(heading)) ** 2
            speed = cruise_speed_mps * clear_factor * aligned_factor
            speed = min(speed, max(min_speed_mps, 0.8 * distance))                      # ease off near the waypoint
            if aligned_factor > 0.2:
                speed = max(speed, min_speed_mps)

        command.linear.x = clamp(speed, -max_linear_mps, max_linear_mps)
        command.angular.z = clamp(turn, -max_angular_rps, max_angular_rps)
        self.cmd_pub.publish(command)


##################### FUNCTION DEFINITION #######################

def wrap(angle):
    '''
    Description:    Wraps an angle, or an array of angles, into the range -pi to pi.

    Args:
        angle       (float or ndarray):     Angle in radians

    Returns:
        wrapped     (float or ndarray):     The same angle between -pi and pi
    '''

    return np.arctan2(np.sin(angle), np.cos(angle))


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
            ebot_nav_class.stop()                                   # never leave the rover rolling after the node ends
        except Exception:
            pass                                                    # context may already be shut down by Ctrl+C
        ebot_nav_class.destroy_node()                               # destroy node after spin ends
        if rclpy.ok():
            rclpy.shutdown()                                        # shutdown process


if __name__ == '__main__':

    main()