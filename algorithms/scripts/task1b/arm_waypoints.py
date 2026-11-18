#!/usr/bin/env python3


'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  This script should be used to implement Task 1B of StrataCobot (SC) Theme (eYRC 2026-27).
*
*  This software is made available on an "AS IS WHERE IS BASIS".
*  Licensee/end user indemnifies and will keep e-Yantra indemnified from
*  any and all claim(s) that emanate from the use of the Software or
*  breach of the terms of this agreement.
*
*****************************************************************************************
'''

# Team ID:          4990
# Theme:            StrataCobot 
# Author List:      Madhesh B S
# Filename:         arm_waypoints.py
# Functions:        main
# Nodes:            Publishing Topics  - [ /delta_twist_cmds, /delta_joint_cmds ]
#                   Subscribing Topics - [ /tcp_pose_raw, /joint_states, /arm_status ]


################### IMPORT MODULES #######################

import rclpy
import sys
import math
from rclpy.node import Node
from control_msgs.msg import JointJog
from controller_manager_msgs.srv import SwitchController
from geometry_msgs.msg import PoseStamped, TwistStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Int32


##################### TASK CONSTANTS #######################

# tool positions in base_link, in metres, taken in this order
waypoints = [
    (-0.4085, -0.5379, 0.1967),   # 1
    (-0.8000, -0.0005, 0.3967),   # 2
    (-0.7430,  0.5280, 0.1967),   # 3
    (-0.4097,  0.5280, 0.1967),   # 4
    (-0.0763,  0.5280, 0.1967),   # 5
]

servo_ns = '/ur_arm_controller'
twist_controller_name = 'delta_twist_controller'
joint_controller_name = 'delta_joint_controller'

base_frame = 'base_link'

joint_names = [
    'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
    'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint',
]

# the arm starts folded with the elbow 20 deg from its limit and the wrist close to a
# singularity - a Cartesian command from there latches almost immediately. this pose
# puts the elbow mid-range and clears the wrist, and is reached in joint space first
open_pose = {
    'shoulder_pan_joint': 0.0,
    'shoulder_lift_joint': -1.20,
    'elbow_joint': -1.60,
    'wrist_1_joint': -1.90,
    'wrist_2_joint': 1.57,
    'wrist_3_joint': 1.57,
}

joint_tolerance = 0.03        # rad, per joint, for deciding the unfold is done
unfold_kp = 0.6
unfold_speed_cap = 0.25       # rad/s per joint, under the controller's 0.35 rad/s cap

approach_kp = 0.8
approach_speed_cap = 0.10     # m/s, under the controller's 0.15 m/s cap
position_tolerance = 0.02     # m, inside the 0.03 m bonus band
hold_time_s = 2.0

# if the arm warns (joint limit or singularity) back off hard and recover slowly once clear
damp_factor = 0.3
damp_floor = 0.02
recover_step = 0.02


##################### CLASS DEFINITION #######################

class arm_waypoints(Node):
    '''
    ___CLASS___

    Description:    Class which drives the UR7e's tool through the task waypoints,
                    unfolding the arm in joint space first and then running a damped
                    proportional controller in end-effector servoing.
    '''

    def __init__(self):
        '''
        Description:    Initialization of class arm_waypoints
        '''

        super().__init__(
            'arm_waypoints_node',
            parameter_overrides=[rclpy.parameter.Parameter(
                'use_sim_time', rclpy.Parameter.Type.BOOL, True)])

        ############ Topic PUBLISHERS ############

        self.twist_pub = self.create_publisher(TwistStamped, '/delta_twist_cmds', 10)
        self.joint_pub = self.create_publisher(JointJog, '/delta_joint_cmds', 10)

        ############ Topic SUBSCRIPTIONS ############

        self.tcp_sub = self.create_subscription(PoseStamped, '/tcp_pose_raw', self.tcpposecb, 20)
        self.joint_sub = self.create_subscription(JointState, '/joint_states', self.jointstatecb, 50)
        self.status_sub = self.create_subscription(Int32, '/arm_status', self.armstatuscb, 10)

        ############ Constructor VARIABLES/OBJECTS ############

        self.switch_cli = self.create_client(SwitchController, f'{servo_ns}/switch_controller')
        self.timer = self.create_timer(0.05, self.process_waypoints)   # 20 Hz control loop

        self.tcp_pos = None          # (x, y, z) tool position, from tcpposecb()
        self.joint_angles = None     # list of 6 joint angles, matched by name, from jointstatecb()
        self.arm_status = None       # latest /arm_status code, from armstatuscb()

        self.wp_index = 0            # which waypoint we are currently driving to
        self.hold_start = None       # time we entered tolerance on the current waypoint
        self.latched = False         # True once a protective stop has fired
        self.speed_scale = 1.0       # damping factor, cut on a warning and recovered when clear

        self.stage = 'UNFOLD'        # 'UNFOLD' (joint servoing) then 'TRACK' (end-effector servoing)
        self.unfold_switch_sent = False
        self.switch_pending = False
        self.switch_future = None
        self.switch_target = None


    def tcpposecb(self, data):
        '''
        Description:    Callback function for the tool pose topic.

        Args:
            data        (PoseStamped):      Pose of the tool, reported in base_link

        Returns:
        '''

        p = data.pose.position
        self.tcp_pos = (p.x, p.y, p.z)


    def jointstatecb(self, data):
        '''
        Description:    Callback function for the joint states topic.

        Args:
            data        (JointState):       Joint feedback published by the arm

        Returns:
        '''

        # match by name - the order on the wire is not promised
        try:
            self.joint_angles = [data.position[data.name.index(j)] for j in joint_names]
        except ValueError:
            pass   # message doesn't carry all six yet, wait for the next one


    def armstatuscb(self, data):
        '''
        Description:    Callback function for the arm status topic.

        Args:
            data        (Int32):            One state code describing what the arm is doing

        Returns:
        '''

        if self.arm_status != data.data:
            self.get_logger().info(f'/arm_status -> {data.data} (stage={self.stage})')
        self.arm_status = data.data


    def switch_controller_async(self, controller):
        '''
        Description:    Starts a switch to the given controller without blocking. The
                        blocking form of this call hangs when made from a timer callback
                        of a node that is already spinning, so this fires the request and
                        lets process_waypoints poll switch_future on later ticks.

        Args:
            controller  (str):                 'twist_controller' or 'joint_controller'

        Returns:
        '''

        if controller == 'twist_controller':
            activate, deactivate = twist_controller_name, joint_controller_name
        else:
            activate, deactivate = joint_controller_name, twist_controller_name

        if not self.switch_cli.service_is_ready():
            return   # caller retries on the next tick

        req = SwitchController.Request()
        req.activate_controllers = [activate]
        req.deactivate_controllers = [deactivate]
        req.strictness = SwitchController.Request.STRICT

        self.switch_future = self.switch_cli.call_async(req)
        self.switch_pending = True
        self.switch_target = controller


    def process_waypoints(self):
        '''
        Description:    Timer callback that unfolds the arm and then drives the tool
                        through the waypoints, one at a time, holding each for
                        hold_time_s once inside position_tolerance.

        Args:

        Returns:
        '''

        if self.joint_angles is None or self.arm_status is None:
            return

        now = self.get_clock().now()

        # a protective stop latches - the run is over, keep streaming zero so the
        # dead-man switch doesn't also see us as gone
        if 20 <= self.arm_status < 30:
            if not self.latched:
                self.get_logger().error(f'protective stop latched: code {self.arm_status}')
                self.latched = True
            if self.stage == 'TRACK':
                self.publish_twist((0.0, 0.0, 0.0))
            return

        # a controller switch is in flight - wait for it rather than issuing another command
        if self.switch_pending:
            if self.switch_future.done():
                result = self.switch_future.result()
                ok = bool(result.ok) if result is not None else False
                self.switch_pending = False
                if ok:
                    self.get_logger().info(f'switched to {self.switch_target}')
                    if self.switch_target == 'twist_controller':
                        self.stage = 'TRACK'
                else:
                    self.get_logger().warn(f'switch to {self.switch_target} failed, retrying')
                    self.switch_controller_async(self.switch_target)
            return

        # ---- unfold: joint servoing out of the folded start pose ----
        if self.stage == 'UNFOLD':
            if not self.unfold_switch_sent:
                self.unfold_switch_sent = True
                self.switch_controller_async('joint_controller')
                return

            errors = [open_pose[j] - self.joint_angles[i] for i, j in enumerate(joint_names)]
            max_error = max(abs(e) for e in errors)

            if max_error <= joint_tolerance:
                self.publish_joint_velocities([0.0] * 6)
                self.get_logger().info('unfold complete, switching back to end-effector servoing')
                self.switch_controller_async('twist_controller')
                return

            velocities = [max(-unfold_speed_cap, min(unfold_speed_cap, unfold_kp * e)) for e in errors]
            self.publish_joint_velocities(velocities)
            return

        # ---- track: end-effector servoing through the waypoints ----
        if self.tcp_pos is None:
            return

        if self.arm_status in (10, 11):
            self.speed_scale = max(damp_floor, self.speed_scale * damp_factor)
        elif self.arm_status == 0:
            self.speed_scale = min(1.0, self.speed_scale + recover_step)

        if self.wp_index >= len(waypoints):
            self.publish_twist((0.0, 0.0, 0.0))
            return

        target = waypoints[self.wp_index]
        error = [target[i] - self.tcp_pos[i] for i in range(3)]
        distance = math.sqrt(sum(e * e for e in error))

        linear = [approach_kp * e for e in error]
        magnitude = math.sqrt(sum(c * c for c in linear))
        if magnitude > approach_speed_cap:
            linear = [c * (approach_speed_cap / magnitude) for c in linear]
        linear = [c * self.speed_scale for c in linear]

        if distance <= position_tolerance:
            linear = [0.0, 0.0, 0.0]   # command a hard stop rather than let it coast
            if self.hold_start is None:
                self.hold_start = now
                self.get_logger().info(f'waypoint {self.wp_index + 1}: in tolerance, holding')
            elif (now - self.hold_start).nanoseconds / 1e9 >= hold_time_s:
                self.get_logger().info(f'waypoint {self.wp_index + 1}: hold complete')
                self.wp_index += 1
                self.hold_start = None
        else:
            self.hold_start = None

        self.publish_twist(tuple(linear))


    def publish_twist(self, linear):
        '''
        Description:    Publishes a TwistStamped with the given linear velocity and
                        zero angular velocity, stamped in base_link.

        Args:
            linear      (tuple):            (vx, vy, vz) in m/s

        Returns:
        '''

        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = base_frame
        msg.twist.linear.x, msg.twist.linear.y, msg.twist.linear.z = linear
        self.twist_pub.publish(msg)


    def publish_joint_velocities(self, velocities):
        '''
        Description:    Publishes a JointJog carrying the given velocity for each
                        joint, in joint_names order.

        Args:
            velocities  (list):              6 velocities in rad/s, in joint_names order

        Returns:
        '''

        msg = JointJog()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.joint_names = joint_names
        msg.velocities = velocities
        self.joint_pub.publish(msg)


##################### FUNCTION DEFINITION #######################

def main():
    '''
    Description:    Main function which creates a ROS node and spins around for the
                    arm_waypoints class to perform its task
    '''

    rclpy.init(args=sys.argv)

    node = rclpy.create_node('arm_waypoints_process')

    node.get_logger().info('Node created: Arm waypoints process')

    arm_waypoints_class = arm_waypoints()

    rclpy.spin(arm_waypoints_class)

    arm_waypoints_class.destroy_node()

    rclpy.shutdown()


if __name__ == '__main__':

    main()