#!/usr/bin/env python3

'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  This script should be used to implement Task 3A (manipulation) of StrataCobot (SC)
*  Theme (eYRC 2026-27).
*
*  This software is made available on an "AS IS WHERE IS BASIS".
*  Licensee/end user indemnifies and will keep e-Yantra indemnified from
*  any and all claim(s) that emanate from the use of the Software or
*  breach of the terms of this agreement.
*
*****************************************************************************************
'''

# Team ID:          4990
# Author List:      Madhesh B S, Jeya Surya K, Nithishkumar J, Abdiel Zion S
# Filename:         task3A_manipulation.py
# Functions:
#                   calculate_transit_elevation, compute_segment_clearance,
#                   compute_adaptive_offset, main
# Nodes:            Publishing Topics  - [ /delta_twist_cmds, /delta_joint_cmds,
#                                          /handover/package_removed ]
#                   Subscribing Topics - [ /tcp_pose_raw, /joint_states, /arm_status,
#                                          /ur7e/end_effector/force_magnitude,
#                                          /handover/ebot_ready, /tf, /tf_static ]
#                   Services called    - [ /magnet, /ur_arm_controller/switch_controller,
#                                          /ur_arm_controller/unlock_protective_stop ]

################### IMPORT MODULES #######################

from enum import IntEnum
import math
import sys

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import (
    QoSDurabilityPolicy,
    QoSHistoryPolicy,
    QoSProfile,
    QoSReliabilityPolicy,
)
import tf2_ros

from control_msgs.msg import JointJog
from controller_manager_msgs.srv import SwitchController
from geometry_msgs.msg import PoseStamped, TwistStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float32, Int32
from std_srvs.srv import SetBool, Trigger


#################### TASK CONSTANTS #######################

BASE_FRAME = 'base_link'
SERVO_NAMESPACE = '/ur_arm_controller'
TWIST_CONTROLLER_ID = 'delta_twist_controller'
JOINT_CONTROLLER_ID = 'delta_joint_controller'

ORE_TYPES = ('azurite_ore', 'malachite_ore', 'vanadinite_ore')
PACKAGE_FRAME = 'ore_package'

ROBOT_JOINTS = (
    'shoulder_pan_joint',
    'shoulder_lift_joint',
    'elbow_joint',
    'wrist_1_joint',
    'wrist_2_joint',
    'wrist_3_joint',
)

# Cargo rover container interiors in base_link frame 
BIN_LOCATIONS = {
    'azurite_ore':    (-0.0280, 0.6875),
    'malachite_ore':  (-0.3350, 0.6875),
    'vanadinite_ore': (-0.6265, 0.6500),
}

BIN_RELEASE_HEIGHT = 0.08

BIN_APPROACH_HEIGHTS = {
    'azurite_ore': 0.20,
    'malachite_ore': 0.20,
    'vanadinite_ore': 0.12,
}

# Safe routing boundaries and intermediate corridor waypoints
INWARD_CHANNEL_X = -0.38
BASE_SINGULARITY_RADIUS = 0.30
RADIAL_CLEARANCE_LIMIT = 0.65
REST_STATION_WAYPOINT = (-0.50, -0.40, 0.25)

BOUNDARY_CONVEYOR_SPLIT_Y = 0.15
CONVEYOR_BELT_MAX_Y = -0.25
VERTICAL_CLEARANCE_STEP = 0.03
RETRY_PREPOSITION_MAX_DRIFT = 0.16

WAYPOINT_INWARD_CHANNEL_FRONT = (-0.38, 0.35)
WAYPOINT_INWARD_CHANNEL_CENTER = (-0.38, 0.0)
WAYPOINT_INWARD_CHANNEL_BACK = (-0.38, -0.35)
WAYPOINT_EBOT_CLEARANCE = (0.0, -0.45)
WAYPOINT_EBOT_CORRIDOR_ENTRY = (0.35, -0.25)
WAYPOINT_HOPPER_RIGHT_FLANK = (0.40, -0.30)
WAYPOINT_HOPPER_REAR_CORNER = (-0.45, -0.45)
WAYPOINT_HOPPER_APPROACH = (-0.72, -0.15)

# Ore crusher hopper geometry (centered directly over the funnel opening)
HOPPER_COORDINATES = (-0.84, -0.004)
HOPPER_TRANSIT_HEIGHT = 0.35
HOPPER_RELEASE_HEIGHT = 0.31

# eBot geometry and tracking thresholds
EBOT_PEDESTAL_SURFACE_OFFSET = 0.751
PACKAGE_DOCKING_MAX_AGE_SEC = 10.0

# Calibrated posture for smooth open-air arm unfolding
HOMING_JOINT_TARGETS = (-1.980, -2.100, -1.571, -1.041, 1.571, 1.571)
UNFOLD_JOINT_TOLERANCE_RAD = 0.015
UNFOLD_VELOCITY_GAIN = 2.2

# Motion velocity limits
MAX_LINEAR_SPEED = 0.22
MIN_LINEAR_SPEED = 0.02
MAX_ANGULAR_SPEED = 0.55
MAX_JOINT_VELOCITY = 0.45
GAIN_LINEAR = 1.8
GAIN_ANGULAR = 1.8

ORIENTATION_MARGIN_RAD = math.radians(0.6)
CORRIDOR_WAYPOINT_TOLERANCE = 0.055
DESTINATION_TOLERANCE = 0.006
PICKUP_TOLERANCE = 0.0015
APPROACH_STANDOFF_GAP = 0.035
VERIFICATION_LIFT_HEIGHT = 0.040
LIFT_DETECTION_MIN_Z = 0.020

# Reach compensation profiles
TRANSIT_ELEVATION_DEFAULT = 0.20
TRANSIT_ELEVATION_MIN = 0.12
MAX_WORKSPACE_REACH_RADIUS = 0.865
REACH_MAX_SPHERE_RADIUS = 0.77
REACH_ELEVATION_SLOPE = 0.35

# Sensor physics-grounded force thresholds (0.15 kg ore = 1.47 N, 0.30 kg package = 2.94 N)
ORE_HELD_MIN_FORCE_N = 0.70
PACKAGE_HELD_MIN_FORCE_N = 1.80
CONTACT_DETECTION_FORCE_N = 2.20
CONTACT_SAFETY_LIMIT_FORCE_N = 10.0
FORCE_SENSOR_FRESHNESS_SEC = 0.5
FORCE_HISTORY_SAMPLE_LIMIT = 20

# Timing and control parameters
CONTROL_LOOP_PERIOD_SEC = 0.05
SETTLE_DELAY_AFTER_MAGNET_SEC = 0.25
SETTLE_DELAY_AFTER_LIFT_SEC = 0.25
RELEASE_VERIFICATION_TIMEOUT_SEC = 1.2
CONTROLLER_UNFOLD_SETTLE_SEC = 0.5
PERIODIC_LOG_INTERVAL_SEC = 2.0
FORCE_DIAGNOSTIC_INTERVAL_SEC = 0.5
UNLOCK_REQUEST_INTERVAL_SEC = 1.5
TF_LOOKUP_EXPIRY_SEC = 0.6
TOTAL_CONVEYOR_ORES = 4

# Dynamic speed adaptation
WARNING_STATUS_CODES = (10, 11)
SPEED_DAMPING_RATE = 0.35
SPEED_MINIMUM_FLOOR = 0.25
SPEED_RECOVERY_INCREMENT = 0.03


#################### CLASS DEFINITION #######################

class ArmState(IntEnum):
    '''
    ___CLASS___

    Description:    Formal state enumerations for manipulation sequence control.
    '''
    INITIALIZING = 0
    WAITING_SWITCH = 1
    UNFOLDING = 2
    SETTLING = 3
    SELECTING = 4
    FOLLOWING_PATH = 5
    ENGAGING_MAGNET = 6
    WAITING_MAGNET_ACTIVE = 7
    DESCENDING_TO_PICK = 8
    VERIFYING_SEAL = 9
    LIFTING_TO_VERIFY = 10
    CHECKING_CAPTURE = 11
    RETRY_DISENGAGING = 12
    RETRY_PREPOSITIONING = 13
    DISENGAGING_MAGNET = 14
    WAITING_MAGNET_INACTIVE = 15
    VERIFYING_RELEASE = 16
    FAULT = 17
    COMPLETED = 18


class Task3AManipulation(Node):
    '''
    ___CLASS___

    Description:    Primary trajectory generation and manipulation controller for Task 3A.
                    Orchestrates Cartesian pick-and-sort operations for conveyor ores,
                    handover synchronization with eBot, and delivery to the crusher hopper.
    '''

    def __init__(self):
        '''
        Description:    Initialization of class Task3AManipulation
        '''
        super().__init__(
            'arm_manipulation_node',
            parameter_overrides=[
                rclpy.parameter.Parameter('use_sim_time', rclpy.Parameter.Type.BOOL, True)
            ],
        )

        latched_profile = QoSProfile(
            depth=1,
            history=QoSHistoryPolicy.KEEP_LAST,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
        )

        ############ TF LISTENER ############
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        ############ Topic PUBLISHERS ############
        self.twist_publisher = self.create_publisher(TwistStamped, '/delta_twist_cmds', 10)
        self.joint_publisher = self.create_publisher(JointJog, '/delta_joint_cmds', 10)
        self.package_cleared_publisher = self.create_publisher(Bool, '/handover/package_removed', latched_profile)

        ############ Topic SUBSCRIPTIONS ############
        self.tcp_subscriber = self.create_subscription(
            PoseStamped, '/tcp_pose_raw', self.tcp_pose_callback, 10)
        self.joint_subscriber = self.create_subscription(
            JointState, '/joint_states', self.joint_state_callback, 20)
        self.arm_status_subscriber = self.create_subscription(
            Int32, '/arm_status', self.arm_status_callback, 10)
        self.force_subscriber = self.create_subscription(
            Float32, '/ur7e/end_effector/force_magnitude', self.force_sensor_callback, 10)
        self.ebot_ready_subscriber = self.create_subscription(
            Bool, '/handover/ebot_ready', self.ebot_handover_ready_callback, latched_profile)

        ############ Service CLIENTS ############
        self.controller_switch_client = self.create_client(
            SwitchController, f'{SERVO_NAMESPACE}/switch_controller')
        self.magnet_service_client = self.create_client(SetBool, '/magnet')
        self.emergency_unlock_client = self.create_client(
            Trigger, f'{SERVO_NAMESPACE}/unlock_protective_stop')

        ############ State VARIABLES ############
        self.current_tcp_pose = None                          # Most recent Pose of tool center point from /tcp_pose_raw
        self.current_joint_angles = None                      # Six joint angles in radians from /joint_states
        self.hardware_arm_status = None                       # Numeric controller status code from /arm_status
        self.force_history = []                               # Rolling history of contact force magnitudes
        self.latest_force_n = None                            # Most recently sampled force magnitude in Newtons
        self.latest_force_timestamp = None                    # Timestamp of newest force sensor reading
        self.force_diagnostic_log_time = 0.0                  # Rate limiter for periodic contact force log messages

        self.throttle_scaling = 1.0                           # Speed multiplier reduced during joint limit warnings
        self.ebot_docked_ready = False                        # Set to True when eBot reports docked at arm station
        self.package_handover_dispatched = False              # Prevents duplicate publication of /handover/package_removed

        self.pending_switch_future = None                     # Future handle for controller switch service request
        self.pending_magnet_future = None                     # Future handle for magnet actuation service request
        self.last_unlock_request_time = 0.0                   # Timestamp of last emergency unlock service attempt

        self.state = ArmState.INITIALIZING                    # Active phase of manipulation state machine
        self.post_switch_state = None                         # Target state to enter once controller switch completes
        self.active_servo_controller = None                   # Identifier of active controller (twist or joint jog)
        self.state_entry_time = self.get_current_time_sec()   # Timestamp when current state was entered

        self.active_target_identifier = None                  # Frame name of ore or package currently targeted
        self.active_target_type = None                        # Target type ('azurite_ore', etc.) or 'package'
        self.is_handling_package = False                      # True if current object is the eBot handover package
        self.target_object_coords = None                      # Base coordinates (x, y, z) of targeted item
        self.target_pick_elevation = None                     # Reference top-face elevation of targeted item
        self.is_pick_target_frozen = False                    # Locks pick coordinates during final descent against TF noise
        self.pickup_benchmark_position = None                 # Reference pose recorded at contact for lift validation

        self.retry_attempt_counter = 0                        # Number of offset retry attempts made on active object
        self.active_pick_position = None                      # Current commanded pick target (x, y, z) with offset

        self.trajectory_waypoints = []                        # List of via-points for active corridor travel path
        self.current_waypoint_index = 0                       # Index of next via-point to reach in current trajectory
        self.state_after_trajectory = None                    # State to transition into once trajectory is completed

        self.final_release_position = None                    # Destination coordinates in bin or crusher hopper
        self.abort_current_pickup = False                     # Set to True when retry budget is exhausted to bypass item

        self.completed_ores = set()                           # Set of ore frame IDs successfully placed into rover bins
        self.completed_all_items = set()                      # Set of all manipulated item frame IDs including package
        self.unserviceable_ores = set()                       # Set of ore frame IDs skipped due to exhausted attempts
        self.last_periodic_log_time = 0.0                     # Rate limiter for periodic waiting log messages

        ############ Main Timer ############
        self.control_loop_timer = self.create_timer(CONTROL_LOOP_PERIOD_SEC, self.control_loop_tick)
        self.get_logger().info('Task 3A manipulation node initialized and ready.')

    def get_current_time_sec(self):
        '''
        Description:    Returns system clock time in seconds.

        Args:

        Returns:
            seconds     (float): Current time in decimal seconds
        '''
        return self.get_clock().now().nanoseconds / 1e9

    def tcp_pose_callback(self, msg):
        '''
        Description:    Callback for tool center point (TCP) pose in base_link.

        Args:
            msg         (PoseStamped): Incoming TCP pose

        Returns:
        '''
        self.current_tcp_pose = msg.pose

    def joint_state_callback(self, msg):
        '''
        Description:    Callback for robot joint positions.

        Args:
            msg         (JointState): Incoming joint state message

        Returns:
        '''
        angle_mapping = dict(zip(msg.name, msg.position))
        if all(joint in angle_mapping for joint in ROBOT_JOINTS):
            self.current_joint_angles = [angle_mapping[joint] for joint in ROBOT_JOINTS]

    def arm_status_callback(self, msg):
        '''
        Description:    Callback for UR arm controller status codes.

        Args:
            msg         (Int32): Hardware status indicator

        Returns:
        '''
        self.hardware_arm_status = int(msg.data)

    def force_sensor_callback(self, msg):
        '''
        Description:    Callback for the end-effector force sensor.

        Args:
            msg         (Float32): Force magnitude in Newtons

        Returns:
        '''
        magnitude = abs(float(msg.data))
        self.latest_force_n = magnitude
        self.latest_force_timestamp = self.get_current_time_sec()
        self.force_history.append(magnitude)
        if len(self.force_history) > FORCE_HISTORY_SAMPLE_LIMIT:
            self.force_history.pop(0)

    def ebot_handover_ready_callback(self, msg):
        '''
        Description:    Callback receiving eBot readiness at the arm station.

        Args:
            msg         (Bool): eBot handover flag

        Returns:
        '''
        if msg.data and not self.ebot_docked_ready:
            self.get_logger().info('Received /handover/ebot_ready: True from eBot.')
        self.ebot_docked_ready = bool(msg.data)

    def get_rolling_average_force(self, sample_window=5):
        '''
        Description:    Calculates the moving average of recent contact force readings.

        Args:
            sample_window   (int): Number of recent samples to average

        Returns:
            avg_force       (float): Mean force magnitude in Newtons
        '''
        if not self.force_history:
            return 0.0
        selected = self.force_history[-sample_window:]
        return sum(selected) / len(selected)

    def get_current_tool_position(self):
        '''
        Description:    Retrieves current end-effector (x, y, z) in base_link.

        Args:

        Returns:
            coords          (tuple): (x, y, z) Cartesian coordinates
        '''
        if self.current_tcp_pose is None:
            return (0.0, 0.0, 0.0)
        tool_position = self.current_tcp_pose.position
        return (float(tool_position.x), float(tool_position.y), float(tool_position.z))

    def calculate_tool_tilt_error(self):
        '''
        Description:    Computes angular deviation of tool pointing vector from true vertical
                        downward orientation (-Z) using rotation matrix extraction.

        Args:

        Returns:
            tilt_angle      (float): Absolute tilt angle in radians
            angular_rate    (tuple): Proportional (wx, wy, wz) angular velocity command
            tool_alignment  (float): Cosine projection onto downward vector in [0.0, 1.0]
        '''
        if self.current_tcp_pose is None:
            return 0.0, (0.0, 0.0, 0.0), 1.0

        quaternion = self.current_tcp_pose.orientation
        # Compute tool Z-axis projection in base_link frame
        tool_z_column = (
            2.0 * (quaternion.x * quaternion.z + quaternion.w * quaternion.y),
            2.0 * (quaternion.y * quaternion.z - quaternion.w * quaternion.x),
            1.0 - 2.0 * (quaternion.x * quaternion.x + quaternion.y * quaternion.y),
        )

        # Cross product of tool Z with target downward vector (0, 0, -1)
        rotation_axis = (-tool_z_column[1], tool_z_column[0], 0.0)
        axis_magnitude = math.hypot(rotation_axis[0], rotation_axis[1])
        tilt_angle = math.atan2(axis_magnitude, -tool_z_column[2])
        tool_alignment = max(0.0, -tool_z_column[2])

        if axis_magnitude < 1e-9:
            return tilt_angle, (0.0, 0.0, 0.0), tool_alignment

        command_angular_speed = min(MAX_ANGULAR_SPEED, GAIN_ANGULAR * tilt_angle)
        scaling_factor = command_angular_speed / axis_magnitude
        return tilt_angle, (rotation_axis[0] * scaling_factor, rotation_axis[1] * scaling_factor, 0.0), tool_alignment

    def dispatch_twist_command(self, linear_velocity, angular_velocity=(0.0, 0.0, 0.0)):
        '''
        Description:    Publishes linear and angular velocity commands to the twist controller.

        Args:
            linear_velocity (tuple): (vx, vy, vz) linear velocity in m/s
            angular_velocity (tuple): (wx, wy, wz) angular velocity in rad/s

        Returns:
        '''
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = BASE_FRAME
        msg.twist.linear.x, msg.twist.linear.y, msg.twist.linear.z = linear_velocity
        msg.twist.angular.x, msg.twist.angular.y, msg.twist.angular.z = angular_velocity
        self.twist_publisher.publish(msg)

    def dispatch_joint_command(self, joint_velocities):
        '''
        Description:    Publishes joint velocities to the joint controller.

        Args:
            joint_velocities (list): List of 6 joint velocities in rad/s

        Returns:
        '''
        msg = JointJog()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.joint_names = list(ROBOT_JOINTS)
        msg.velocities = [float(joint_velocity) for joint_velocity in joint_velocities]
        self.joint_publisher.publish(msg)

    def signal_package_removed(self):
        '''
        Description:    Publishes notification that ore_package has lifted clear of eBot.

        Args:

        Returns:
        '''
        if self.package_handover_dispatched:
            return
        self.package_handover_dispatched = True
        msg = Bool()
        msg.data = True
        self.package_cleared_publisher.publish(msg)
        self.get_logger().info('ore_package lifted clear of deck; published /handover/package_removed: True')

    def halt_motion(self):
        '''
        Description:    Transmits zero-velocity commands to whichever controller is active.

        Args:

        Returns:
        '''
        if self.active_servo_controller == TWIST_CONTROLLER_ID:
            self.dispatch_twist_command((0.0, 0.0, 0.0))
        elif self.active_servo_controller == JOINT_CONTROLLER_ID:
            self.dispatch_joint_command([0.0] * 6)

    def track_cartesian_target(self, target_coords, pos_tolerance=DESTINATION_TOLERANCE, stop_at_goal=True):
        '''
        Description:    Closed-loop Cartesian proportional motion with dynamic tilt scaling.
                        Maintains continuous cornering when stop_at_goal is False.

        Args:
            target_coords   (tuple): Desired (x, y, z) in base_link
            pos_tolerance   (float): Reached position threshold in metres
            stop_at_goal    (bool):  Whether to publish zero velocity upon reaching

        Returns:
            reached         (bool):  True if target achieved within tolerance
        '''
        current_tool_position = self.get_current_tool_position()
        delta_coordinates = [float(target_val) - current_val for target_val, current_val in zip(target_coords, current_tool_position)]
        distance_to_target = math.sqrt(sum(delta_val * delta_val for delta_val in delta_coordinates))
        tilt_error, angular_velocity, tool_alignment = self.calculate_tool_tilt_error()

        if distance_to_target <= pos_tolerance and tilt_error <= ORIENTATION_MARGIN_RAD:
            if stop_at_goal:
                self.dispatch_twist_command((0.0, 0.0, 0.0))
            return True

        velocity_command = [GAIN_LINEAR * delta_val for delta_val in delta_coordinates]

        # Continuous analytical damping: smoothly scales linear velocity with downward attitude
        damping_factor = tool_alignment ** 3
        velocity_command = [velocity_component * damping_factor for velocity_component in velocity_command]

        speed_magnitude = math.hypot(velocity_command[0], velocity_command[1], velocity_command[2])
        effective_speed_cap = MAX_LINEAR_SPEED * self.throttle_scaling
        if speed_magnitude > effective_speed_cap:
            speed_ratio = effective_speed_cap / speed_magnitude
            velocity_command = [velocity_component * speed_ratio for velocity_component in velocity_command]
        elif 1e-4 < speed_magnitude < MIN_LINEAR_SPEED:
            speed_ratio = MIN_LINEAR_SPEED / speed_magnitude
            velocity_command = [velocity_component * speed_ratio for velocity_component in velocity_command]

        self.dispatch_twist_command(velocity_command, angular_velocity)
        return False

    def transition_state(self, new_state):
        '''
        Description:    Transitions manipulation node state machine to a new state.

        Args:
            new_state   (ArmState): Target state enum

        Returns:
        '''
        self.state = new_state
        self.state_entry_time = self.get_current_time_sec()

    def request_controller_switch(self, activate_id, deactivate_id, next_state):
        '''
        Description:    Requests controller switch from controller manager.

        Args:
            activate_id   (str): Controller to activate
            deactivate_id (str): Controller to deactivate
            next_state    (ArmState): Subsequent state upon success

        Returns:
            success       (bool): True if service request initiated
        '''
        if not self.controller_switch_client.service_is_ready():
            return False
        switch_request = SwitchController.Request()
        switch_request.activate_controllers = [activate_id]
        switch_request.deactivate_controllers = [deactivate_id]
        switch_request.strictness = SwitchController.Request.STRICT
        self.pending_switch_future = self.controller_switch_client.call_async(switch_request)
        self.post_switch_state = next_state
        self.transition_state(ArmState.WAITING_SWITCH)
        self.get_logger().info(f'Switching controller to {activate_id}.')
        return True

    def evaluate_switch_completion(self):
        '''
        Description:    Polls status of pending controller switch service request.

        Args:

        Returns:
            result      (bool or None): True on success, False on error, None if in flight
        '''
        if self.pending_switch_future is None or not self.pending_switch_future.done():
            return None
        switch_future = self.pending_switch_future
        self.pending_switch_future = None
        try:
            switch_response = switch_future.result()
            return bool(switch_response and switch_response.ok)
        except Exception as error_exception:
            self.get_logger().error(f'Controller switch failed: {error_exception}')
            return False

    def request_magnet_actuation(self, power_on, wait_state):
        '''
        Description:    Requests magnet engagement or disengagement.

        Args:
            power_on    (bool): True to activate magnet, False to release
            wait_state  (ArmState): State to wait in for response

        Returns:
            success     (bool): True if service called
        '''
        if not self.magnet_service_client.service_is_ready():
            return False
        magnet_request = SetBool.Request()
        magnet_request.data = bool(power_on)
        self.pending_magnet_future = self.magnet_service_client.call_async(magnet_request)
        self.transition_state(wait_state)
        return True

    def evaluate_magnet_completion(self):
        '''
        Description:    Polls status of pending magnet service request.

        Args:

        Returns:
            result      (bool or None): True on success, False on error, None if in flight
        '''
        if self.pending_magnet_future is None or not self.pending_magnet_future.done():
            return None
        magnet_future = self.pending_magnet_future
        self.pending_magnet_future = None
        try:
            magnet_response = magnet_future.result()
            if magnet_response is not None and magnet_response.success:
                return True
            self.get_logger().warning(f'Magnet request unsuccessful: {getattr(magnet_response, "message", "no response")}')
            return False
        except Exception as error_exception:
            self.get_logger().error(f'Magnet service call exception: {error_exception}')
            return False

    def scan_available_conveyor_ores(self):
        '''
        Description:    Scans TF buffer for uncollected ore transforms on the conveyor.

        Args:

        Returns:
            detections  (list): List of (frame_id, ore_type, (x, y, z)) tuples
        '''
        current_time_ns = self.get_clock().now().nanoseconds
        valid_items = []
        for ore_type in ORE_TYPES:
            for ore_index in (1, 2):
                frame_name = f'{ore_type}_{ore_index}'
                try:
                    transform_stamped = self.tf_buffer.lookup_transform(
                        BASE_FRAME, frame_name, rclpy.time.Time())
                except Exception:
                    continue

                stamp_ns = (transform_stamped.header.stamp.sec * 1_000_000_000
                            + transform_stamped.header.stamp.nanosec)
                record_age = (current_time_ns - stamp_ns) / 1e9
                if record_age < -0.05 or record_age > TF_LOOKUP_EXPIRY_SEC:
                    continue

                translation = transform_stamped.transform.translation
                valid_items.append((frame_name, ore_type, (translation.x, translation.y, translation.z)))
        return valid_items

    def locate_ebot_package_target(self):
        '''
        Description:    Locates ore_package using direct TF from perception or resilient
                        geometric offset relative to ebot_base_link.

        Args:

        Returns:
            coords      (tuple or None): (x, y, z) in base_link, or None if unavailable
        '''
        # 1. Primary: Direct ore_package TF from perception
        try:
            transform_stamped = self.tf_buffer.lookup_transform(
                BASE_FRAME, PACKAGE_FRAME, rclpy.time.Time())
            now_ns = self.get_clock().now().nanoseconds
            stamp_ns = (transform_stamped.header.stamp.sec * 1_000_000_000
                        + transform_stamped.header.stamp.nanosec)
            record_age = (now_ns - stamp_ns) / 1e9
            allowable_age = PACKAGE_DOCKING_MAX_AGE_SEC if self.ebot_docked_ready else TF_LOOKUP_EXPIRY_SEC
            if -0.05 <= record_age <= allowable_age:
                translation = transform_stamped.transform.translation
                return (float(translation.x), float(translation.y), float(translation.z))
        except Exception:
            pass

        # 2. Resilient fallback: Compute from docked ebot_base_link
        if self.ebot_docked_ready:
            try:
                transform_stamped = self.tf_buffer.lookup_transform(
                    BASE_FRAME, 'ebot_base_link', rclpy.time.Time())
                translation = transform_stamped.transform.translation
                package_x = float(translation.x)
                package_y = float(translation.y)
                package_z = float(translation.z) + EBOT_PEDESTAL_SURFACE_OFFSET
                self.get_logger().info(
                    f'Resolved package from ebot_base_link: ({package_x:.3f}, {package_y:.3f}, {package_z:.3f}) in base_link.',
                    throttle_duration_sec=4.0)
                return (package_x, package_y, package_z)
            except Exception:
                pass

        return None

    def plan_corridor_trajectory(self, start_xyz, goal_xyz, target_elevation=None):
        '''
        Description:    Plans safe intermediate waypoints avoiding the central shoulder
                        singularity and structural boundaries.

        Args:
            start_xyz        (tuple): Starting (x, y, z)
            goal_xyz         (tuple): Destination (x, y, z)
            target_elevation (float): Approach clearance height

        Returns:
            trajectory       (list):  List of ((x, y, z), tolerance) tuples
        '''
        start_y = start_xyz[1]
        goal_y = goal_xyz[1]
        crosses_boundary = (
            (start_y < -BOUNDARY_CONVEYOR_SPLIT_Y and goal_y > BOUNDARY_CONVEYOR_SPLIT_Y)
            or (start_y > BOUNDARY_CONVEYOR_SPLIT_Y and goal_y < -BOUNDARY_CONVEYOR_SPLIT_Y)
        )

        planned_waypoints = []
        if crosses_boundary:
            start_z = calculate_transit_elevation(start_xyz[0], start_xyz[1])
            if start_xyz[2] < start_z - VERTICAL_CLEARANCE_STEP:
                planned_waypoints.append(((start_xyz[0], start_xyz[1], start_z), CORRIDOR_WAYPOINT_TOLERANCE))

            transit_height = TRANSIT_ELEVATION_DEFAULT
            if start_y < goal_y:
                # Conveyor -> Rover: route inward to channel and enter container side
                planned_waypoints.append(((WAYPOINT_INWARD_CHANNEL_CENTER[0], WAYPOINT_INWARD_CHANNEL_CENTER[1], transit_height), CORRIDOR_WAYPOINT_TOLERANCE))
                planned_waypoints.append(((WAYPOINT_INWARD_CHANNEL_FRONT[0], WAYPOINT_INWARD_CHANNEL_FRONT[1], transit_height), CORRIDOR_WAYPOINT_TOLERANCE))
            else:
                # Rover -> Conveyor: exit container side through channel
                planned_waypoints.append(((WAYPOINT_INWARD_CHANNEL_FRONT[0], WAYPOINT_INWARD_CHANNEL_FRONT[1], transit_height), CORRIDOR_WAYPOINT_TOLERANCE))
                planned_waypoints.append(((WAYPOINT_INWARD_CHANNEL_CENTER[0], WAYPOINT_INWARD_CHANNEL_CENTER[1], transit_height), CORRIDOR_WAYPOINT_TOLERANCE))
        else:
            min_radial_clearance = compute_segment_clearance((start_xyz[0], start_xyz[1]), (goal_xyz[0], goal_xyz[1]))
            if min_radial_clearance < BASE_SINGULARITY_RADIUS:
                via_z = calculate_transit_elevation(REST_STATION_WAYPOINT[0], REST_STATION_WAYPOINT[1])
                planned_waypoints.append(((REST_STATION_WAYPOINT[0], REST_STATION_WAYPOINT[1], via_z), CORRIDOR_WAYPOINT_TOLERANCE))

        if target_elevation is not None:
            planned_waypoints.append(((goal_xyz[0], goal_xyz[1], target_elevation), CORRIDOR_WAYPOINT_TOLERANCE))

        planned_waypoints.append((goal_xyz, DESTINATION_TOLERANCE))
        return planned_waypoints

    def select_next_work_item(self):
        '''
        Description:    Selects the next item to manipulate, strictly completing all
                        conveyor ores first before proceeding to eBot package handover.

        Args:

        Returns:
        '''
        # 1. Process all conveyor ores first
        conveyor_ores = [
            item for item in self.scan_available_conveyor_ores()
            if item[0] not in self.completed_ores | self.unserviceable_ores and item[2][1] < CONVEYOR_BELT_MAX_Y
        ]

        if conveyor_ores:
            tool_current = self.get_current_tool_position()
            target_frame, ore_type, target_pos = min(
                conveyor_ores, key=lambda item_entry: math.dist(tool_current, item_entry[2]))

            self.active_target_identifier = target_frame
            self.active_target_type = ore_type
            self.is_handling_package = False
            self.target_object_coords = tuple(float(coord_val) for coord_val in target_pos)
            self.target_pick_elevation = self.target_object_coords[2]
            self.is_pick_target_frozen = False
            self.retry_attempt_counter = 0
            self.abort_current_pickup = False
            self.pickup_benchmark_position = None

            lateral_offset, height_offset = compute_adaptive_offset(self.retry_attempt_counter)
            pick_x = self.target_object_coords[0] + lateral_offset[0]
            pick_y = self.target_object_coords[1] + lateral_offset[1]
            horizontal_range = math.hypot(pick_x, pick_y)
            if horizontal_range > MAX_WORKSPACE_REACH_RADIUS:
                scaling_ratio = MAX_WORKSPACE_REACH_RADIUS / horizontal_range
                pick_x *= scaling_ratio
                pick_y *= scaling_ratio

            self.active_pick_position = (pick_x, pick_y, self.target_pick_elevation + height_offset)
            standoff_xyz = (pick_x, pick_y, self.active_pick_position[2] + APPROACH_STANDOFF_GAP)

            approach_elevation = calculate_transit_elevation(pick_x, pick_y)
            self.trajectory_waypoints = self.plan_corridor_trajectory(
                tool_current, standoff_xyz, target_elevation=approach_elevation)
            self.current_waypoint_index = 0
            self.state_after_trajectory = ArmState.ENGAGING_MAGNET

            bin_x, bin_y = BIN_LOCATIONS[ore_type]
            self.final_release_position = (bin_x, bin_y, BIN_RELEASE_HEIGHT)

            self.get_logger().info(
                f'Picking {target_frame} at ({self.target_object_coords[0]:.3f}, '
                f'{self.target_object_coords[1]:.3f}, {self.target_object_coords[2]:.3f}); '
                f'dropping at ({self.final_release_position[0]:.3f}, '
                f'{self.final_release_position[1]:.3f}, {self.final_release_position[2]:.3f}).')
            self.transition_state(ArmState.FOLLOWING_PATH)
            return

        # 2. Conveyor ores completed -> Check eBot ore_package handover
        ores_done = len(self.completed_ores | self.unserviceable_ores) >= TOTAL_CONVEYOR_ORES
        package_done = (PACKAGE_FRAME in self.completed_all_items)

        if ores_done and not package_done:
            if self.ebot_docked_ready:
                package_position = self.locate_ebot_package_target()
                if package_position is not None:
                    self.active_target_identifier = PACKAGE_FRAME
                    self.active_target_type = 'package'
                    self.is_handling_package = True
                    self.target_object_coords = package_position
                    self.target_pick_elevation = package_position[2]
                    self.is_pick_target_frozen = False
                    self.retry_attempt_counter = 0
                    self.abort_current_pickup = False
                    self.pickup_benchmark_position = None

                    lateral_offset, height_offset = compute_adaptive_offset(self.retry_attempt_counter)
                    pick_x, pick_y = package_position[:2]
                    self.active_pick_position = (pick_x + lateral_offset[0], pick_y + lateral_offset[1], self.target_pick_elevation + height_offset)

                    tool_current = self.get_current_tool_position()
                    standoff_xyz = (pick_x, pick_y, self.active_pick_position[2] + APPROACH_STANDOFF_GAP)
                    transit_z = HOPPER_TRANSIT_HEIGHT

                    # Why: The eBot docks in quadrant 4. Routing via negative-Y clearance waypoints ensures
                    # shoulder_pan_joint rotates monotonically forward, preventing it from hitting its -2*pi limit.
                    package_approach_waypoints = []
                    if tool_current[2] < transit_z - VERTICAL_CLEARANCE_STEP:
                        package_approach_waypoints.append(((tool_current[0], tool_current[1], transit_z), CORRIDOR_WAYPOINT_TOLERANCE))

                    if tool_current[1] > BOUNDARY_CONVEYOR_SPLIT_Y:
                        package_approach_waypoints.append(((WAYPOINT_INWARD_CHANNEL_FRONT[0], WAYPOINT_INWARD_CHANNEL_FRONT[1], transit_z), CORRIDOR_WAYPOINT_TOLERANCE))
                        package_approach_waypoints.append(((WAYPOINT_INWARD_CHANNEL_CENTER[0], WAYPOINT_INWARD_CHANNEL_CENTER[1], transit_z), CORRIDOR_WAYPOINT_TOLERANCE))
                        package_approach_waypoints.append(((WAYPOINT_INWARD_CHANNEL_BACK[0], WAYPOINT_INWARD_CHANNEL_BACK[1], transit_z), CORRIDOR_WAYPOINT_TOLERANCE))
                    elif tool_current[0] < INWARD_CHANNEL_X or tool_current[1] < -0.20:
                        package_approach_waypoints.append(((WAYPOINT_INWARD_CHANNEL_BACK[0], WAYPOINT_INWARD_CHANNEL_BACK[1], transit_z), CORRIDOR_WAYPOINT_TOLERANCE))

                    package_approach_waypoints.append(((WAYPOINT_EBOT_CLEARANCE[0], WAYPOINT_EBOT_CLEARANCE[1], transit_z), CORRIDOR_WAYPOINT_TOLERANCE))
                    package_approach_waypoints.append(((WAYPOINT_EBOT_CORRIDOR_ENTRY[0], WAYPOINT_EBOT_CORRIDOR_ENTRY[1], transit_z), CORRIDOR_WAYPOINT_TOLERANCE))
                    package_approach_waypoints.append(((pick_x, pick_y, transit_z), CORRIDOR_WAYPOINT_TOLERANCE))
                    package_approach_waypoints.append((standoff_xyz, DESTINATION_TOLERANCE))

                    self.trajectory_waypoints = package_approach_waypoints
                    self.current_waypoint_index = 0
                    self.state_after_trajectory = ArmState.ENGAGING_MAGNET

                    self.final_release_position = (HOPPER_COORDINATES[0], HOPPER_COORDINATES[1], HOPPER_RELEASE_HEIGHT)
                    self.get_logger().info(
                        f'Selected {PACKAGE_FRAME} at ({package_position[0]:.3f}, {package_position[1]:.3f}, {package_position[2]:.3f}); '
                        f'destination: crusher hopper.')
                    self.transition_state(ArmState.FOLLOWING_PATH)
                    return

            # eBot not docked yet: hold at rest station
            current_time = self.get_current_time_sec()
            if current_time - self.last_periodic_log_time >= PERIODIC_LOG_INTERVAL_SEC:
                self.last_periodic_log_time = current_time
                self.get_logger().info(
                    f'All conveyor ores sorted; waiting for eBot handover (ebot_ready: {self.ebot_docked_ready}).')
            holding_position = self.get_current_tool_position()
            safe_rest_z = max(holding_position[2], calculate_transit_elevation(REST_STATION_WAYPOINT[0], REST_STATION_WAYPOINT[1]))
            self.track_cartesian_target(
                (REST_STATION_WAYPOINT[0], REST_STATION_WAYPOINT[1], safe_rest_z),
                pos_tolerance=CORRIDOR_WAYPOINT_TOLERANCE)
            return

        # 3. Overall completion check
        if ores_done and package_done:
            self.transition_state(ArmState.COMPLETED)
            self.get_logger().info('Task 3A COMPLETE: All 4 ores and ore_package successfully manipulated!')

    def get_live_target_position(self):
        '''
        Description:    Fetches active target's latest published TF position.

        Args:

        Returns:
            coords      (tuple or None): Latest (x, y, z) or None if expired
        '''
        if not self.active_target_identifier:
            return None
        try:
            transform_stamped = self.tf_buffer.lookup_transform(
                BASE_FRAME, self.active_target_identifier, rclpy.time.Time())
        except Exception:
            return None

        now_ns = self.get_clock().now().nanoseconds
        stamp_ns = (transform_stamped.header.stamp.sec * 1_000_000_000 + transform_stamped.header.stamp.nanosec)
        record_age = (now_ns - stamp_ns) / 1e9
        if record_age < -0.05 or record_age > TF_LOOKUP_EXPIRY_SEC:
            return None
        translation = transform_stamped.transform.translation
        return (float(translation.x), float(translation.y), float(translation.z))

    def update_pick_target_location(self):
        '''
        Description:    Refreshes pick aim with latest TF measurements unless locked.

        Args:

        Returns:
        '''
        live_point = self.get_live_target_position()
        if live_point is not None and not self.is_pick_target_frozen:
            self.target_object_coords = (live_point[0], live_point[1], self.target_pick_elevation)
        if self.target_object_coords is None:
            return

        lateral_offset, height_offset = compute_adaptive_offset(self.retry_attempt_counter)
        pick_x = self.target_object_coords[0] + lateral_offset[0]
        pick_y = self.target_object_coords[1] + lateral_offset[1]
        horizontal_range = math.hypot(pick_x, pick_y)
        if horizontal_range > MAX_WORKSPACE_REACH_RADIUS:
            scaling_ratio = MAX_WORKSPACE_REACH_RADIUS / horizontal_range
            pick_x *= scaling_ratio
            pick_y *= scaling_ratio

        self.active_pick_position = (pick_x, pick_y, self.target_pick_elevation + height_offset)

    def is_payload_currently_grasped(self):
        '''
        Description:    Evaluates force sensor against payload weight thresholds
                        (ore nominal 1.47 N, package nominal 2.94 N).

        Args:

        Returns:
            grasped     (bool): True if contact force indicates payload is held
        '''
        if self.latest_force_n is None or self.latest_force_timestamp is None:
            return False
        if self.get_current_time_sec() - self.latest_force_timestamp > FORCE_SENSOR_FRESHNESS_SEC:
            return False
        threshold = PACKAGE_HELD_MIN_FORCE_N if self.is_handling_package else ORE_HELD_MIN_FORCE_N
        return self.get_rolling_average_force(5) >= threshold

    def control_loop_tick(self):
        '''
        Description:    Main 20 Hz periodic controller step executing state transitions.

        Args:

        Returns:
        '''
        # 1. Protective stop auto-recovery
        if self.hardware_arm_status is not None and 20 <= self.hardware_arm_status <= 23:
            self.halt_motion()
            current_time = self.get_current_time_sec()
            if current_time - self.last_unlock_request_time >= UNLOCK_REQUEST_INTERVAL_SEC:
                self.last_unlock_request_time = current_time
                if self.emergency_unlock_client.service_is_ready():
                    self.get_logger().warn(
                        f'Protective stop {self.hardware_arm_status} active. Calling unlock service...')
                    self.emergency_unlock_client.call_async(Trigger.Request())
            return

        if self.state == ArmState.FAULT:
            self.halt_motion()
            return

        if self.state == ArmState.COMPLETED:
            if self.active_servo_controller == TWIST_CONTROLLER_ID:
                self.dispatch_twist_command((0.0, 0.0, 0.0))
            return

        # Adaptive speed damping on hardware warning flags
        if self.hardware_arm_status in WARNING_STATUS_CODES:
            self.throttle_scaling = max(SPEED_MINIMUM_FLOOR, self.throttle_scaling * SPEED_DAMPING_RATE)
        elif self.hardware_arm_status == 0:
            self.throttle_scaling = min(1.0, self.throttle_scaling + SPEED_RECOVERY_INCREMENT)

        # 2. System Startup and Controller Handshake
        if self.state == ArmState.INITIALIZING:
            if (self.current_tcp_pose is None or self.current_joint_angles is None
                    or self.hardware_arm_status is None):
                return
            if self.controller_switch_client.service_is_ready():
                self.request_controller_switch(JOINT_CONTROLLER_ID, TWIST_CONTROLLER_ID, ArmState.UNFOLDING)
            return

        if self.state == ArmState.WAITING_SWITCH:
            switch_success = self.evaluate_switch_completion()
            if switch_success is None:
                return
            if not switch_success:
                self.get_logger().error('Controller switch request rejected.')
                self.transition_state(ArmState.FAULT)
                return
            self.active_servo_controller = (
                JOINT_CONTROLLER_ID if self.post_switch_state == ArmState.UNFOLDING else TWIST_CONTROLLER_ID)
            self.transition_state(self.post_switch_state)
            return

        # 3. Open-Air Arm Unfolding
        if self.state == ArmState.UNFOLDING:
            joint_position_errors = [target_angle - current_angle for target_angle, current_angle in zip(HOMING_JOINT_TARGETS, self.current_joint_angles)]
            max_joint_deviation = max(abs(error_val) for error_val in joint_position_errors)
            if max_joint_deviation < UNFOLD_JOINT_TOLERANCE_RAD:
                self.dispatch_joint_command([0.0] * 6)
                self.transition_state(ArmState.SETTLING)
                return
            velocity_magnitude = min(MAX_JOINT_VELOCITY, UNFOLD_VELOCITY_GAIN * max_joint_deviation)
            self.dispatch_joint_command([(joint_error / max_joint_deviation) * velocity_magnitude for joint_error in joint_position_errors])
            return

        if self.state == ArmState.SETTLING:
            self.dispatch_joint_command([0.0] * 6)
            if self.get_current_time_sec() - self.state_entry_time >= CONTROLLER_UNFOLD_SETTLE_SEC:
                if not self.request_controller_switch(TWIST_CONTROLLER_ID, JOINT_CONTROLLER_ID, ArmState.SELECTING):
                    self.dispatch_twist_command((0.0, 0.0, 0.0))
            return

        # 4. Item Selection
        if self.state == ArmState.SELECTING:
            self.select_next_work_item()
            return

        # 5. Path Tracking
        if self.state == ArmState.FOLLOWING_PATH:
            if self.current_waypoint_index < len(self.trajectory_waypoints):
                target_waypoint, tolerance_margin = self.trajectory_waypoints[self.current_waypoint_index]
                is_terminal = (self.current_waypoint_index == len(self.trajectory_waypoints) - 1)
                if self.track_cartesian_target(target_waypoint, pos_tolerance=tolerance_margin, stop_at_goal=is_terminal):
                    self.current_waypoint_index += 1
            else:
                self.is_pick_target_frozen = True
                self.transition_state(self.state_after_trajectory)
            return

        # 6. Magnet Engagement & Descent
        if self.state == ArmState.ENGAGING_MAGNET:
            self.dispatch_twist_command((0.0, 0.0, 0.0))
            self.request_magnet_actuation(True, ArmState.WAITING_MAGNET_ACTIVE)
            return

        if self.state == ArmState.WAITING_MAGNET_ACTIVE:
            self.dispatch_twist_command((0.0, 0.0, 0.0))
            magnet_success = self.evaluate_magnet_completion()
            if magnet_success is None:
                return
            if not magnet_success:
                self.get_logger().error('Failed to engage magnet tool.')
                self.transition_state(ArmState.FAULT)
                return
            self.transition_state(ArmState.DESCENDING_TO_PICK)
            return

        if self.state == ArmState.DESCENDING_TO_PICK:
            self.update_pick_target_location()
            force_fresh = (
                self.latest_force_timestamp is not None
                and self.get_current_time_sec() - self.latest_force_timestamp < FORCE_SENSOR_FRESHNESS_SEC
            )
            if force_fresh and self.latest_force_n >= CONTACT_SAFETY_LIMIT_FORCE_N:
                self.get_logger().warn(f'{self.active_target_identifier} contact force reached {self.latest_force_n:.1f} N; checking seal.')
                self.initiate_capture_validation()
                return

            if force_fresh and self.latest_force_n >= CONTACT_DETECTION_FORCE_N:
                self.transition_state(ArmState.VERIFYING_SEAL)
                return

            if self.track_cartesian_target(self.active_pick_position, pos_tolerance=PICKUP_TOLERANCE):
                self.transition_state(ArmState.VERIFYING_SEAL)
            return

        if self.state == ArmState.VERIFYING_SEAL:
            self.update_pick_target_location()
            self.track_cartesian_target(self.active_pick_position, pos_tolerance=PICKUP_TOLERANCE)
            if self.get_current_time_sec() - self.force_diagnostic_log_time >= FORCE_DIAGNOSTIC_INTERVAL_SEC:
                self.force_diagnostic_log_time = self.get_current_time_sec()
                tool_position = self.get_current_tool_position()
                self.get_logger().info(
                    f'Pick verify {self.active_target_identifier}: force={self.latest_force_n:.2f} N, '
                    f'tool=({tool_position[0]:.3f}, {tool_position[1]:.3f}, {tool_position[2]:.3f}).')
            if self.is_payload_currently_grasped():
                self.initiate_capture_validation()
                return
            elapsed = self.get_current_time_sec() - self.state_entry_time
            if elapsed >= SETTLE_DELAY_AFTER_MAGNET_SEC:
                self.initiate_capture_validation()
            return

        if self.state == ArmState.LIFTING_TO_VERIFY:
            lift_target_position = (
                self.active_pick_position[0],
                self.active_pick_position[1],
                self.active_pick_position[2] + VERIFICATION_LIFT_HEIGHT,
            )
            if self.track_cartesian_target(lift_target_position, pos_tolerance=DESTINATION_TOLERANCE):
                self.transition_state(ArmState.CHECKING_CAPTURE)
            return

        if self.state == ArmState.CHECKING_CAPTURE:
            self.dispatch_twist_command((0.0, 0.0, 0.0))
            if self.get_current_time_sec() - self.state_entry_time < SETTLE_DELAY_AFTER_LIFT_SEC:
                return

            # Evaluates whether the payload rose with the tool via TF and verifies that
            # the load cell reads a normal gravitational tension matching the object weight.
            live_coordinates = self.get_live_target_position()
            reference_coordinates = self.pickup_benchmark_position
            target_followed_lift = (
                live_coordinates is not None and reference_coordinates is not None
                and (live_coordinates[2] - reference_coordinates[2] >= LIFT_DETECTION_MIN_Z)
            )
            force_confirms_payload = self.is_payload_currently_grasped()

            if target_followed_lift or force_confirms_payload:
                self.get_logger().info(
                    f'{self.active_target_identifier} captured successfully (followed={target_followed_lift}, force={self.latest_force_n:.2f} N).')
                self.pickup_benchmark_position = None

                if self.is_handling_package:
                    self.signal_package_removed()
                    # Why: We carry the package along the perimeter of the robot base rather than cutting across.
                    # This avoids the central singularity column and aligns the arm directly over the hopper funnel.
                    self.trajectory_waypoints = [
                        ((self.active_pick_position[0], self.active_pick_position[1], HOPPER_TRANSIT_HEIGHT), CORRIDOR_WAYPOINT_TOLERANCE),
                        ((WAYPOINT_HOPPER_RIGHT_FLANK[0], WAYPOINT_HOPPER_RIGHT_FLANK[1], HOPPER_TRANSIT_HEIGHT), CORRIDOR_WAYPOINT_TOLERANCE),
                        ((WAYPOINT_EBOT_CLEARANCE[0], WAYPOINT_EBOT_CLEARANCE[1], HOPPER_TRANSIT_HEIGHT), CORRIDOR_WAYPOINT_TOLERANCE),
                        ((WAYPOINT_HOPPER_REAR_CORNER[0], WAYPOINT_HOPPER_REAR_CORNER[1], HOPPER_TRANSIT_HEIGHT), CORRIDOR_WAYPOINT_TOLERANCE),
                        ((WAYPOINT_HOPPER_APPROACH[0], WAYPOINT_HOPPER_APPROACH[1], HOPPER_TRANSIT_HEIGHT), CORRIDOR_WAYPOINT_TOLERANCE),
                        ((HOPPER_COORDINATES[0], HOPPER_COORDINATES[1], HOPPER_TRANSIT_HEIGHT), CORRIDOR_WAYPOINT_TOLERANCE),
                        (self.final_release_position, DESTINATION_TOLERANCE),
                    ]
                else:
                    tool_current = self.get_current_tool_position()
                    approach_elevation = BIN_APPROACH_HEIGHTS[self.active_target_type]
                    self.trajectory_waypoints = self.plan_corridor_trajectory(
                        tool_current, self.final_release_position, target_elevation=approach_elevation)

                self.current_waypoint_index = 0
                self.state_after_trajectory = ArmState.DISENGAGING_MAGNET
                self.transition_state(ArmState.FOLLOWING_PATH)
                return

            # Why: When a grasp fails, perception depth noise or slight conveyor shift is usually the cause.
            # We use an adaptive 3-step ladder to test deeper penetration and slight lateral re-centering.
            if self.retry_attempt_counter < 3:
                self.retry_attempt_counter += 1
                lateral_offset, height_offset = compute_adaptive_offset(self.retry_attempt_counter)
                self.get_logger().warn(
                    f'{self.active_target_identifier} seal missed; executing recovery attempt {self.retry_attempt_counter}/3 '
                    f'with offset ({lateral_offset[0]:+.3f}, {lateral_offset[1]:+.3f}, {height_offset:+.3f}) m.')
                self.request_magnet_actuation(False, ArmState.RETRY_DISENGAGING)
                return

            # Exhausted attempts
            self.get_logger().warn(f'{self.active_target_identifier} pickup attempts exhausted; bypassing item.')
            if not self.is_handling_package:
                self.unserviceable_ores.add(self.active_target_identifier)
            self.abort_current_pickup = True
            self.request_magnet_actuation(False, ArmState.RETRY_DISENGAGING)
            return

        if self.state == ArmState.RETRY_DISENGAGING:
            self.dispatch_twist_command((0.0, 0.0, 0.0))
            magnet_success = self.evaluate_magnet_completion()
            if magnet_success is None:
                return
            if not magnet_success:
                self.get_logger().error('Could not disengage magnet during retry reset.')
                self.transition_state(ArmState.FAULT)
                return
            if self.abort_current_pickup:
                self.abort_current_pickup = False
                current_tool_position = self.get_current_tool_position()
                safe_transit_z = calculate_transit_elevation(current_tool_position[0], current_tool_position[1])
                self.trajectory_waypoints = [((current_tool_position[0], current_tool_position[1], safe_transit_z), CORRIDOR_WAYPOINT_TOLERANCE)]
                self.current_waypoint_index = 0
                self.state_after_trajectory = ArmState.SELECTING
                self.active_target_identifier = None
                self.transition_state(ArmState.FOLLOWING_PATH)
            else:
                self.transition_state(ArmState.RETRY_PREPOSITIONING)
            return

        if self.state == ArmState.RETRY_PREPOSITIONING:
            self.update_pick_target_location()
            standoff_position = (
                self.active_pick_position[0],
                self.active_pick_position[1],
                self.active_pick_position[2] + APPROACH_STANDOFF_GAP,
            )
            if math.dist(self.get_current_tool_position(), standoff_position) > RETRY_PREPOSITION_MAX_DRIFT:
                self.transition_state(ArmState.SELECTING)
            elif self.track_cartesian_target(standoff_position, pos_tolerance=DESTINATION_TOLERANCE):
                self.transition_state(ArmState.ENGAGING_MAGNET)
            return

        # 7. Payload Release Execution
        if self.state == ArmState.DISENGAGING_MAGNET:
            self.dispatch_twist_command((0.0, 0.0, 0.0))
            self.request_magnet_actuation(False, ArmState.WAITING_MAGNET_INACTIVE)
            return

        if self.state == ArmState.WAITING_MAGNET_INACTIVE:
            self.dispatch_twist_command((0.0, 0.0, 0.0))
            magnet_success = self.evaluate_magnet_completion()
            if magnet_success is None:
                return
            if not magnet_success:
                self.get_logger().error('Failed to disengage magnet at destination.')
                self.transition_state(ArmState.FAULT)
                return
            self.transition_state(ArmState.VERIFYING_RELEASE)
            return

        if self.state == ArmState.VERIFYING_RELEASE:
            self.dispatch_twist_command((0.0, 0.0, 0.0))
            force_fresh = (
                self.latest_force_timestamp is not None
                and self.get_current_time_sec() - self.latest_force_timestamp < FORCE_SENSOR_FRESHNESS_SEC
            )
            released = (force_fresh and not self.is_payload_currently_grasped())
            timeout = (self.get_current_time_sec() - self.state_entry_time > RELEASE_VERIFICATION_TIMEOUT_SEC)

            if released or timeout:
                if self.is_handling_package:
                    self.completed_all_items.add(self.active_target_identifier)
                    self.get_logger().info(f'{self.active_target_identifier} released cleanly into crusher hopper.')
                    self.trajectory_waypoints = [
                        ((HOPPER_COORDINATES[0], HOPPER_COORDINATES[1], HOPPER_TRANSIT_HEIGHT), DESTINATION_TOLERANCE),
                        ((WAYPOINT_HOPPER_REAR_CORNER[0], WAYPOINT_HOPPER_REAR_CORNER[1], TRANSIT_ELEVATION_DEFAULT), CORRIDOR_WAYPOINT_TOLERANCE),
                    ]
                else:
                    self.completed_ores.add(self.active_target_identifier)
                    self.completed_all_items.add(self.active_target_identifier)
                    self.get_logger().info(
                        f'{self.active_target_identifier} released in cargo rover bin ({len(self.completed_ores)}/{TOTAL_CONVEYOR_ORES}).')

                    # Retreat inward from bin toward shoulder axis to remain well within reach
                    bin_x, bin_y = BIN_LOCATIONS[self.active_target_type]
                    radial_distance = math.hypot(bin_x, bin_y)
                    scaling_ratio = min(1.0, RADIAL_CLEARANCE_LIMIT / radial_distance)
                    retreat_x = bin_x * scaling_ratio
                    retreat_y = bin_y * scaling_ratio
                    retreat_z = calculate_transit_elevation(retreat_x, retreat_y)
                    self.trajectory_waypoints = [
                        ((retreat_x, retreat_y, retreat_z), CORRIDOR_WAYPOINT_TOLERANCE),
                    ]

                self.current_waypoint_index = 0
                self.state_after_trajectory = ArmState.SELECTING
                self.active_target_identifier = None
                self.transition_state(ArmState.FOLLOWING_PATH)
            return

    def initiate_capture_validation(self):
        '''
        Description:    Saves benchmark position and begins verification lift.

        Args:

        Returns:
        '''
        self.pickup_benchmark_position = (self.get_live_target_position() or self.target_object_coords)
        tool_position = self.get_current_tool_position()
        _, height_offset = compute_adaptive_offset(self.retry_attempt_counter)
        self.get_logger().info(
            f'Verifying capture of {self.active_target_identifier}; offset={height_offset:+.3f} m, '
            f'force={self.latest_force_n:.2f} N, tool=({tool_position[0]:.3f}, {tool_position[1]:.3f}, {tool_position[2]:.3f}).')
        self.transition_state(ArmState.LIFTING_TO_VERIFY)


#################### FUNCTION DEFINITION #######################

def calculate_transit_elevation(coord_x, coord_y):
    '''
    Description:    Calculates reach-adaptive clearance height based on horizontal distance
                    from the robot shoulder axis.

    Args:
        coord_x     (float):    X position in base_link frame
        coord_y     (float):    Y position in base_link frame

    Returns:
        elevation   (float):    Clearance elevation in metres
    '''
    radial_distance = math.hypot(coord_x, coord_y)
    excess_reach = max(0.0, radial_distance - REACH_MAX_SPHERE_RADIUS)
    drop_offset = excess_reach / REACH_ELEVATION_SLOPE
    clamped_val = max(TRANSIT_ELEVATION_MIN, TRANSIT_ELEVATION_DEFAULT - drop_offset)
    return min(TRANSIT_ELEVATION_DEFAULT, clamped_val)


def compute_segment_clearance(start_point, end_point):
    '''
    Description:    Determines the shortest perpendicular distance from the robot base
                    origin (0, 0) to a line segment connecting two Cartesian points.

    Args:
        start_point (tuple):    Starting (x, y) coordinates
        end_point   (tuple):    Target (x, y) coordinates

    Returns:
        min_dist    (float):    Minimum radial clearance distance from the shoulder axis
    '''
    delta_x = end_point[0] - start_point[0]
    delta_y = end_point[1] - start_point[1]
    segment_length_squared = delta_x * delta_x + delta_y * delta_y
    if segment_length_squared < 1e-9:
        return math.hypot(start_point[0], start_point[1])
    projection_ratio = max(0.0, min(1.0, -(start_point[0] * delta_x + start_point[1] * delta_y) / segment_length_squared))
    nearest_x = start_point[0] + projection_ratio * delta_x
    nearest_y = start_point[1] + projection_ratio * delta_y
    return math.hypot(nearest_x, nearest_y)


def compute_adaptive_offset(attempt_count):
    '''
    Description:    Generates tactile-guided spatial recovery offsets if initial capture misses.
                    Attempt 0: nominal target (0, 0, 0).
                    Attempt 1: deeper vertical penetration (-2.0 mm) to ensure spring contact.
                    Attempt 2: slight lateral offset (+4.0 mm in X) to counter visual skew.
                    Attempt 3: opposite lateral offset (-4.0 mm in X).

    Args:
        attempt_count   (int): Attempt index (0 = nominal)

    Returns:
        offset_vector   (tuple): ((delta_x, delta_y), delta_z) in metres
    '''
    schedule = (
        ((0.000, 0.000), 0.0000),
        ((0.000, 0.000), -0.0020),
        ((0.004, 0.000), -0.0015),
        ((-0.004, 0.000), -0.0015),
    )
    selected_index = max(0, min(attempt_count, len(schedule) - 1))
    return schedule[selected_index]


def main(args=None):
    '''
    Description:    Main entry point initializing ROS 2 and spinning the manipulation node.

    Args:
        args    (list): Optional command line arguments

    Returns:
    '''
    rclpy.init(args=args)
    node = Task3AManipulation() 
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass  # normal Ctrl+C exit
    except RuntimeError:
        # rclpy raises this when the context is shut down mid-message
        if rclpy.ok():
            raise  # a real error, not a shutdown
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
