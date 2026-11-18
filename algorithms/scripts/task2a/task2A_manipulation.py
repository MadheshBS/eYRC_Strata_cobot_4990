#!/usr/bin/env python3


'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  This script should be used to implement Task 2A (manipulation) of StrataCobot (SC)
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
# Author List:      Madhesh B S
# Filename:         task2A_manipulation.py
# Functions:        transit_height, main
# Nodes:            Publishing Topics  - [ /delta_twist_cmds, /delta_joint_cmds ]
#                   Subscribing Topics - [ /tcp_pose_raw, /joint_states, /arm_status,
#                                          /ur7e/end_effector/force_magnitude, /tf, /tf_static ]
#                   Services called    - [ /magnet, /ur_arm_controller/switch_controller,
#                                          /ur_arm_controller/unlock_protective_stop ]


################### IMPORT MODULES #######################

import rclpy
import sys
import math
import tf2_ros
from rclpy.node import Node
from control_msgs.msg import JointJog
from controller_manager_msgs.srv import SwitchController
from geometry_msgs.msg import PoseStamped, TwistStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Int32, Float32
from std_srvs.srv import SetBool, Trigger


##################### TASK CONSTANTS #######################

############ Ores and frames ############

ore_types = ['azurite_ore', 'malachite_ore', 'vanadinite_ore']
ore_ids = (1, 2)                            # at most two ores of each kind
expected_ores = 4                           # the scan ends early once this many have been seen

base_frame = 'base_link'
servo_namespace = '/ur_arm_controller'
twist_controller_name = 'delta_twist_controller'
joint_controller_name = 'delta_joint_controller'
force_topic = '/ur7e/end_effector/force_magnitude'

joint_names = [
    'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
    'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint',
]

# Unfold pose from Task 1B: elbow mid-range, wrist clear of the singularity.
open_pose = {
    'shoulder_pan_joint': 0.0,
    'shoulder_lift_joint': -1.20,
    'elbow_joint': -1.60,
    'wrist_1_joint': -1.90,
    'wrist_2_joint': 1.57,
    'wrist_3_joint': 1.57,
}

# Ores are only picked while their y (base_link) is below this. The conveyor is on the arm's
# right (negative y), so anything at a larger y is already in a container.
conveyor_max_y = -0.20

############ Containers ############

# The cargo rover is fixed in the world at (-0.93719, 2.5537, 0.568798) and the arm's base_link is
# at (-0.597278, 1.8653, 0.8825) with no rotation (kepler_world/model.sdf and spawn_ur7e.launch.py
# in the official repository). The rover's collision mesh, read in base_link, gives the container
# interiors, all between y = 0.486 and y = 0.889:
#       vanadinite (next to the crusher)            x from -0.755 to -0.498
#       malachite  (middle)                         x from -0.488 to -0.182
#       azurite    (farthest, level with the base)  x from -0.172 to  0.116
# The wall tops are at z = -0.030 and the floor at z = -0.165. The ore is 0.1016 m wide, so the
# Task 1B waypoints (y = 0.528) left it overhanging the arm-side wall, whose inner face is at
# y = 0.486, and the ore caught the rim.
#
# Tool (x, y) where each kind is released: the centre of each interior. The vanadinite point is
# pulled in to y = 0.65, still clear of the walls, because it is the furthest from the base.
container_xy = {
    'azurite_ore':    (-0.0280, 0.6875),
    'malachite_ore':  (-0.3350, 0.6875),
    'vanadinite_ore': (-0.6265, 0.6500),
}

# Tool height at release. The ore hangs 0.076 m below the tool, so its bottom is then about 4 mm
# above the wall tops and it falls roughly 0.2 m to the floor.
drop_z = 0.08

# Tool height while arriving over each container, before the last descent. The two nearer
# containers are approached above the wall tops; the vanadinite one is the furthest from the base,
# where a lower tool is also further reachable.
approach_z = {
    'azurite_ore': 0.30,
    'malachite_ore': 0.30,
    'vanadinite_ore': 0.12,
}

############ Routes ############

# A straight sideways move is only allowed while the tool stays at least this far (m, in x-y) from
# the base axis. Closer than that the arm nears its shoulder singularity and latches, so the move
# goes round the back through via_point_back instead.
base_clearance_m = 0.30
via_point_back = (-0.5500, 0.0000, 0.3967)

# After a drop the tool goes up and in to this distance from the base, because straight up from
# the far container is out of reach.
retreat_radius_m = 0.65

transit_z = 0.40                            # tool height for sideways moves close to the base
transit_z_min = 0.17                        # lowest transit height, used at the edge of the reach
full_reach_radius_m = 0.77                  # beyond this radius the transit height starts to drop
reach_slope_m = 0.35                        # metres of extra radius that lower the transit height by 1 m

hover_above_m = 0.12                        # lift height above the ore's top face
fast_above_m = 0.04                         # the fast descent stops this far above the top face
magnet_on_above_m = 0.012                   # the magnet is energised inside this height
contact_below_m = 0.004                     # the slow descent aims this far below the top face (the tool is sprung)
overtravel_limit_m = 0.03                   # the slow descent gives up this far below the top face

############ Tolerances (distance at which a move counts as done) ############

waypoint_tol_m = 0.03                       # moves that only pass through a height or a point
via_tol_m = 0.04                            # via point and retreat
align_tol_m = 0.01                          # above the ore, and the end of the fast descent
lift_tol_m = 0.02
contact_tol_m = 0.002
drop_tol_m = 0.006
joint_tolerance = 0.03                      # rad, for the unfold

############ Speeds ############

approach_kp = 2.5                           # 1/s, speed per metre of remaining distance
min_speed_mps = 0.015                       # floor so a move never stalls near its target
transit_speed = 0.14                        # m/s, the controller caps the tool at 0.15
fast_descent_speed = 0.12
slow_descent_speed = 0.02
lift_speed = 0.06                           # also used for the climb with an ore on the magnet
recover_speed = 0.04
unfold_kp = 0.6
unfold_speed_cap = 0.25                     # rad/s

############ Tilt correction ############

# The magnet face must stay level to capture an ore. The servo is asked to turn the tool about the
# base_link x and y axes until its axis points straight down again.
tilt_kp = 1.5                               # rad/s of correction per unit of axis error
tilt_cap = 0.10                             # rad/s, well under the controller's 0.35 rad/s cap
tilt_deadband = 0.009                       # rad (0.5 deg): smaller tilts are left alone
tilt_max_fix = 0.35                         # rad (20 deg): a larger error means something else is wrong
tilt_scan_ok = 0.02                         # rad (1.1 deg): the scan waits until the tool is this level

############ Force checks ############

press_force_n = 1.2                         # the descent stops when the tool pushes this hard (1.5 N reached the collision warning)
hold_force_min_n = 0.9                      # after the lift, a held ore (0.15 kg) reads about 1.47 N
hold_lost_force_n = 0.5                     # below this in transit the ore may have been lost
lost_confirm_s = 1.5                        # the force must stay low this long before the ore counts as lost
lost_min_phase_s = 1.0                      # no verdict in the first second of a carry phase
force_buffer_length = 40                    # readings kept
press_window = 5                            # readings averaged to detect contact
hold_window = 20                            # readings averaged to detect a lost ore
verify_window = 30                          # readings averaged after the lift

############ Timing ############

control_period_s = 0.05                     # 20 Hz control loop
dwell_s = 0.5                               # wait on the ore with the magnet on
verify_s = 0.6                              # wait after the lift before reading the force
release_s = 0.6                             # wait for the ore to leave the magnet
refine_s = 0.4                              # time spent re-measuring the ore from above
recover_s = 1.5                             # climb after unlocking a protective stop
unlock_retry_s = 1.0                        # gap between unlock calls
carry_log_period_s = 0.5

fresh_age_s = 1.0                           # an ore transform older than this is not trusted
scan_min_s = 1.0
scan_timeout_s = 12.0
refine_min_samples = 3
refine_move_m = 0.01                        # a refined position this far off sends the arm back to align

max_attempts = 3                            # tries per ore
max_latches = 6                             # protective stops before the run is abandoned

############ /arm_status ############

status_clear = 0
status_warning_codes = (10, 11)             # joint-limit and singularity warnings
status_latch_range = (20, 30)               # critical codes that need an unlock
damp_factor = 0.3                           # speed scale applied on each warning tick
damp_floor = 0.2                            # the scale never drops below this
recover_step = 0.02                         # scale regained on each clear tick

############ Phase groups, used to resume after a protective stop ############

setup_phases = ('TO_JOINT', 'UNFOLD', 'TO_TWIST', 'SCAN')
pick_phases = ('RAISE', 'VIA_A', 'ALIGN', 'REFINE', 'DESCEND_FAST', 'DESCEND_SLOW',
               'DWELL', 'RETRY_WAIT', 'PICK_SELECT')
carry_phases = ('LIFT', 'VERIFY', 'TRANSIT_UP', 'VIA_C', 'ALIGN_C', 'DESCEND_C')


##################### CLASS DEFINITION #######################

class arm_manipulation(Node):
    '''
    ___CLASS___

    Description:    Unfolds the UR7e, reads the ore transforms from the perception node,
                    then picks each ore off the conveyor with the magnet, checks the hold
                    on the force reading and drops it in the container for its kind. A
                    protective stop is unlocked and the run continues. The node finishes
                    when every ore has been handled.
    '''

    def __init__(self):
        '''
        Description:    Initialization of class arm_manipulation
        '''

        super().__init__(
            'arm_manipulation_node',
            parameter_overrides=[rclpy.parameter.Parameter(
                'use_sim_time', rclpy.Parameter.Type.BOOL, True)])

        ############ Topic PUBLISHERS ############

        self.twist_pub = self.create_publisher(TwistStamped, '/delta_twist_cmds', 10)
        self.joint_pub = self.create_publisher(JointJog, '/delta_joint_cmds', 10)

        ############ Topic SUBSCRIPTIONS ############

        self.tcp_sub = self.create_subscription(PoseStamped, '/tcp_pose_raw', self.tcpposecb, 20)
        self.joint_sub = self.create_subscription(JointState, '/joint_states', self.jointstatecb, 50)
        self.status_sub = self.create_subscription(Int32, '/arm_status', self.armstatuscb, 10)
        self.force_sub = self.create_subscription(Float32, force_topic, self.forcecb, 50)

        ############ Service CLIENTS ############

        self.switch_cli = self.create_client(SwitchController, f'{servo_namespace}/switch_controller')
        self.unlock_cli = self.create_client(Trigger, f'{servo_namespace}/unlock_protective_stop')
        self.magnet_cli = self.create_client(SetBool, '/magnet')

        ############ Constructor VARIABLES/OBJECTS ############

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.tcp_pos = None                     # tool position (x, y, z) in base_link (from tcpposecb())
        self.tcp_axis = None                    # tool axis as a unit vector in base_link (from tcpposecb())
        self.joint_angles = None                # joint angles in joint_names order (from jointstatecb())
        self.arm_status = None                  # latest /arm_status code (from armstatuscb())
        self.force_samples = []                 # last force_buffer_length readings (from forcecb())

        self.controller = 'twist'               # which input controller is live
        self.switch_future = None               # pending controller switch
        self.switch_target = None
        self.speed_scale = 1.0                  # 1.0 normally, reduced while the arm warns

        self.phase = 'TO_JOINT'
        self.phase_t0 = None                    # simulated time the phase began
        self.finished = False                   # True once the node has nothing left to do

        self.magnet_request = None              # True/False waiting to be sent
        self.magnet_future = None
        self.magnet_on_sent = False             # the magnet has been switched on for this pick

        self.scan_samples = {}                  # {ore name: [(x, y, z), ...]} readings during the scan
        self.refine_samples = []                # readings taken from above the ore
        self.ores = {}                          # {ore name: [x, y, z]} top-face centres
        self.done = set()                       # ores already dropped
        self.attempts = {}                      # {ore name: tries so far}
        self.current = None                     # name of the ore being handled
        self.refined_once = False
        self.via_goal = None                    # via point for the current move, or None

        self.low_force_since = None             # when the force first dropped below hold_lost_force_n
        self.last_carry_log = 0.0

        self.latch_active = False
        self.latch_count = 0
        self.phase_at_latch = None
        self.resume_phase = None
        self.unlock_future = None
        self.unlock_t = 0.0

        # one handler per phase of the state machine
        self.phase_handlers = {
            'TO_JOINT': self.phase_to_joint,
            'UNFOLD': self.phase_unfold,
            'TO_TWIST': self.phase_to_twist,
            'SCAN': self.phase_scan,
            'PICK_SELECT': self.phase_pick_select,
            'RAISE': self.phase_raise,
            'VIA_A': self.phase_via_to_ore,
            'ALIGN': self.phase_align,
            'REFINE': self.phase_refine,
            'DESCEND_FAST': self.phase_descend_fast,
            'DESCEND_SLOW': self.phase_descend_slow,
            'DWELL': self.phase_dwell,
            'LIFT': self.phase_lift,
            'VERIFY': self.phase_verify,
            'RETRY_WAIT': self.phase_retry_wait,
            'TRANSIT_UP': self.phase_transit_up,
            'VIA_C': self.phase_via_to_container,
            'ALIGN_C': self.phase_align_container,
            'DESCEND_C': self.phase_descend_container,
            'RELEASE': self.phase_release,
            'RETREAT': self.phase_retreat,
            'RECOVER': self.phase_recover,
            'FINISHED': self.phase_finished,
        }

        self.timer = self.create_timer(control_period_s, self.process_manipulation)

    ############ Callbacks ############

    def tcpposecb(self, data):
        '''
        Description:    Callback function for the tool pose topic. Stores the position and
                        the direction of the tool axis.

        Args:
            data        (PoseStamped):      Pose of the tool, reported in base_link

        Returns:
        '''

        position = data.pose.position
        self.tcp_pos = (position.x, position.y, position.z)

        # the tool's z axis in base_link is the third column of its rotation matrix
        orientation = data.pose.orientation
        self.tcp_axis = (2.0 * (orientation.x * orientation.z + orientation.w * orientation.y),
                         2.0 * (orientation.y * orientation.z - orientation.w * orientation.x),
                         1.0 - 2.0 * (orientation.x ** 2 + orientation.y ** 2))

    def jointstatecb(self, data):
        '''
        Description:    Callback function for the joint states topic. Joints are matched by
                        name, so the order of the message does not matter.

        Args:
            data        (JointState):       Joint feedback published by the arm

        Returns:
        '''

        try:
            self.joint_angles = [data.position[data.name.index(joint)] for joint in joint_names]
        except ValueError:
            pass                                # a message without all six joints is skipped

    def armstatuscb(self, data):
        '''
        Description:    Callback function for the arm status topic. Logs every change.

        Args:
            data        (Int32):            One state code describing what the arm is doing

        Returns:
        '''

        if self.arm_status != data.data:
            self.get_logger().info(f'/arm_status -> {data.data} (phase={self.phase})')
        self.arm_status = data.data

    def forcecb(self, data):
        '''
        Description:    Callback function for the force at the tool. Keeps the last
                        force_buffer_length readings so a mean can be taken.

        Args:
            data        (Float32):          External force at the tool in newtons

        Returns:
        '''

        self.force_samples.append(float(data.data))
        if len(self.force_samples) > force_buffer_length:
            self.force_samples.pop(0)

    ############ Time, phase and bookkeeping ############

    def now_s(self):
        '''
        Description:    Current simulated time in seconds.

        Args:

        Returns:
            seconds     (float):            Simulated time
        '''

        return self.get_clock().now().nanoseconds / 1e9

    def set_phase(self, name):
        '''
        Description:    Moves the state machine to a new phase and restarts its timer.

        Args:
            name        (str):              Name of the phase to enter

        Returns:
        '''

        self.phase = name
        self.phase_t0 = self.now_s()
        self.low_force_since = None
        self.get_logger().info(f'phase -> {name}' + (f' ({self.current})' if self.current else ''))

    def count_attempt(self):
        '''
        Description:    Counts one more try for the ore being handled.

        Args:

        Returns:
        '''

        self.attempts[self.current] = self.attempts.get(self.current, 0) + 1

    def current_ore(self):
        '''
        Description:    Top-face centre of the ore being handled.

        Args:

        Returns:
            position    (list or None):     [x, y, z] in base_link, None when no ore is selected
        '''

        return self.ores.get(self.current)

    def current_container(self):
        '''
        Description:    Release point for the kind of the ore being handled.

        Args:

        Returns:
            point       (tuple or None):    (x, y) in base_link, None when no ore is selected
        '''

        if self.current is None:
            return None
        return container_xy[self.kind_of(self.current)]

    def kind_of(self, name):
        '''
        Description:    Ore kind from a frame name, e.g. 'azurite_ore_2' gives 'azurite_ore'.

        Args:
            name        (str):              Ore frame name

        Returns:
            kind        (str):              Entry of ore_types
        '''

        return name.rsplit('_', 1)[0]

    def tool_position_text(self):
        '''
        Description:    Tool position and its distance from the base axis, for log lines.

        Args:

        Returns:
            text        (str):              "x=.. y=.. z=.. radius=.."
        '''

        x, y, z = self.tcp_pos
        return f'x={x:.3f} y={y:.3f} z={z:.3f} radius={math.hypot(x, y):.3f}'

    ############ Force and ore readings ############

    def mean_force(self, count):
        '''
        Description:    Mean of the last `count` force readings.

        Args:
            count       (int):              How many readings to average

        Returns:
            mean        (float or None):    None when fewer than count/2 readings exist
        '''

        samples = self.force_samples[-count:]
        if len(samples) < max(3, count // 2):
            return None
        return sum(samples) / len(samples)

    def holding(self):
        '''
        Description:    True while the force reading says something is on the magnet.

        Args:

        Returns:
            holding     (bool):             True when the recent mean force is above the lost threshold
        '''

        mean = self.mean_force(hold_window)
        return mean is not None and mean >= hold_lost_force_n

    def ore_lost_in_transit(self, now, elapsed):
        '''
        Description:    Decides whether the ore has really come off the magnet while being
                        carried. The force must stay below the lost threshold for
                        lost_confirm_s, so a brief dip while the arm moves does not release
                        a held ore. Also logs force and position twice a second.

        Args:
            now         (float):            Simulated time in seconds
            elapsed     (float):            Seconds spent in the current phase

        Returns:
            lost        (bool):             True once the loss is confirmed
        '''

        mean = self.mean_force(hold_window)

        if now - self.last_carry_log >= carry_log_period_s:
            self.last_carry_log = now
            self.get_logger().info(
                f'carrying {self.current}: force={mean} {self.tool_position_text()} '
                f'tilt={math.degrees(self.tilt_rad()):.1f}deg phase={self.phase}')

        if mean is not None and mean < hold_lost_force_n:
            if self.low_force_since is None:
                self.low_force_since = now
            return elapsed > lost_min_phase_s and now - self.low_force_since >= lost_confirm_s

        self.low_force_since = None
        return False

    def read_ore_frames(self):
        '''
        Description:    Looks up every possible ore frame in base_link and keeps those that
                        were published recently and lie on the conveyor.

        Args:

        Returns:
            found       (dict):             {ore name: (x, y, z)} for ores in view right now
        '''

        found = {}
        now = self.now_s()

        for kind in ore_types:
            for ore_id in ore_ids:
                name = f'{kind}_{ore_id}'
                try:
                    transform = self.tf_buffer.lookup_transform(base_frame, name, rclpy.time.Time())
                except (tf2_ros.LookupException, tf2_ros.ConnectivityException,
                        tf2_ros.ExtrapolationException):
                    continue

                stamp = transform.header.stamp.sec + transform.header.stamp.nanosec * 1e-9
                if now - stamp > fresh_age_s:
                    continue

                translation = transform.transform.translation
                if translation.y > conveyor_max_y:
                    continue                    # already in a container, or a ghost of one
                found[name] = (translation.x, translation.y, translation.z)

        return found

    def median_position(self, samples):
        '''
        Description:    Median of each coordinate over a list of readings.

        Args:
            samples     (list):             (x, y, z) readings

        Returns:
            position    (list):             [x, y, z]
        '''

        middle = len(samples) // 2
        return [sorted(sample[axis] for sample in samples)[middle] for axis in range(3)]

    ############ Services ############

    def set_magnet(self, on):
        '''
        Description:    Queues a magnet on/off request. It is sent from the timer, without
                        blocking, and process_manipulation waits for the reply.

        Args:
            on          (bool):             True energises, False releases

        Returns:
        '''

        self.magnet_request = bool(on)
        self.get_logger().info(f'magnet -> {"on" if on else "off"}')

    def magnet_busy(self):
        '''
        Description:    Sends a queued magnet request when the service is ready and says
                        whether a request is still outstanding.

        Args:

        Returns:
            busy        (bool):             True until the last magnet call has been answered
        '''

        # collect the reply of a call already sent
        if self.magnet_future is not None:
            if not self.magnet_future.done():
                return True
            try:
                result = self.magnet_future.result()
                if result is not None and not result.success:
                    self.get_logger().warn('magnet service reported failure')
            except Exception as error:
                self.get_logger().warn(f'magnet call failed: {error}')
            self.magnet_future = None

        # send the queued request as soon as the service is up
        if self.magnet_request is not None:
            if self.magnet_cli.service_is_ready():
                request = SetBool.Request()
                request.data = self.magnet_request
                self.magnet_future = self.magnet_cli.call_async(request)
                self.magnet_request = None
            return True

        return False

    def switch_controller_async(self, controller):
        '''
        Description:    Starts a switch to the given input controller without blocking.

        Args:
            controller  (str):              'twist' or 'joint'

        Returns:
        '''

        if controller == 'twist':
            activate, deactivate = twist_controller_name, joint_controller_name
        else:
            activate, deactivate = joint_controller_name, twist_controller_name

        if not self.switch_cli.service_is_ready():
            return

        request = SwitchController.Request()
        request.activate_controllers = [activate]
        request.deactivate_controllers = [deactivate]
        request.strictness = SwitchController.Request.STRICT

        self.switch_future = self.switch_cli.call_async(request)
        self.switch_target = controller

    def finish_controller_switch(self):
        '''
        Description:    Handles the reply of a controller switch. On success the next phase
                        starts; on failure the switch is sent again.

        Args:

        Returns:
        '''

        if not self.switch_future.done():
            return

        result = self.switch_future.result()
        succeeded = bool(result.ok) if result is not None else False
        self.switch_future = None

        if succeeded:
            self.controller = self.switch_target
            self.get_logger().info(f'switched to {self.switch_target}')
            self.set_phase('UNFOLD' if self.switch_target == 'joint' else 'SCAN')
        else:
            self.get_logger().warn(f'switch to {self.switch_target} failed, retrying')
            self.switch_controller_async(self.switch_target)

    ############ Route planning ############

    def segment_min_radius(self, start_xy, end_xy):
        '''
        Description:    Smallest distance from the base axis to a straight segment in x-y.

        Args:
            start_xy    (tuple):            (x, y) where the segment starts
            end_xy      (tuple):            (x, y) where the segment ends

        Returns:
            radius      (float):            Metres
        '''

        dx, dy = end_xy[0] - start_xy[0], end_xy[1] - start_xy[1]
        length_squared = dx * dx + dy * dy
        if length_squared < 1e-9:
            return math.hypot(start_xy[0], start_xy[1])

        # parameter of the point on the segment closest to the origin, kept inside the segment
        along = max(0.0, min(1.0, -(start_xy[0] * dx + start_xy[1] * dy) / length_squared))
        return math.hypot(start_xy[0] + along * dx, start_xy[1] + along * dy)

    def plan_via(self, goal_xy):
        '''
        Description:    Decides whether a straight sideways move from the tool's current
                        position to goal_xy is safe. If it would pass too close to the base
                        axis (the shoulder singularity), returns the via point that goes
                        round the back instead.

        Args:
            goal_xy     (tuple):            (x, y) where the move ends

        Returns:
            via         (tuple or None):    None for a direct move, else (x, y, z) to pass through
        '''

        radius = self.segment_min_radius((self.tcp_pos[0], self.tcp_pos[1]), goal_xy)
        if radius >= base_clearance_m:
            self.get_logger().info(f'direct move, passes {radius:.2f} m from the base axis')
            return None

        self.get_logger().info(
            f'direct move would pass {radius:.2f} m from the base axis, going round the back')
        return via_point_back

    ############ Tilt ############

    def tilt_rad(self):
        '''
        Description:    Angle between the tool axis and straight down.

        Args:

        Returns:
            tilt        (float):            Radians, 0 when the magnet face is level
        '''

        if self.tcp_axis is None:
            return 0.0
        return math.acos(max(-1.0, min(1.0, -self.tcp_axis[2])))

    def tilt_correction(self):
        '''
        Description:    Angular velocity about the base_link x and y axes that turns the tool
                        axis back towards straight down. Zero inside the deadband, and zero
                        when the tool points somewhere else altogether.

        Args:

        Returns:
            correction  (tuple):            (wx, wy) in rad/s, scaled down with the rest of the motion near a warning
        '''

        if self.tcp_axis is None:
            return 0.0, 0.0

        tilt = self.tilt_rad()
        if tilt < tilt_deadband or tilt > tilt_max_fix:
            return 0.0, 0.0

        # the rotation that takes the axis to straight down is axis x down = (-ay, ax, 0)
        wx = -tilt_kp * self.tcp_axis[1]
        wy = tilt_kp * self.tcp_axis[0]
        magnitude = math.hypot(wx, wy)
        if magnitude > tilt_cap:
            wx *= tilt_cap / magnitude
            wy *= tilt_cap / magnitude

        return wx * self.speed_scale, wy * self.speed_scale

    ############ Motion commands ############

    def publish_twist(self, linear):
        '''
        Description:    Publishes a TwistStamped in base_link with the given linear velocity
                        and the tilt correction as angular velocity.

        Args:
            linear      (tuple):            (vx, vy, vz) in m/s

        Returns:
        '''

        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = base_frame
        msg.twist.linear.x, msg.twist.linear.y, msg.twist.linear.z = linear
        msg.twist.angular.x, msg.twist.angular.y = self.tilt_correction()
        self.twist_pub.publish(msg)

    def publish_joint_velocities(self, velocities):
        '''
        Description:    Publishes a JointJog carrying a velocity for each joint.

        Args:
            velocities  (list):             6 velocities in rad/s, in joint_names order

        Returns:
        '''

        msg = JointJog()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.joint_names = joint_names
        msg.velocities = velocities
        self.joint_pub.publish(msg)

    def publish_zero(self):
        '''
        Description:    Streams a zero command to whichever controller is live, so the
                        command stream never goes stale and the arm holds still.

        Args:

        Returns:
        '''

        if self.controller == 'twist':
            self.publish_twist((0.0, 0.0, 0.0))
        else:
            self.publish_joint_velocities([0.0] * 6)

    def drive_to(self, target, cap, tol):
        '''
        Description:    One step of a proportional move of the tool towards a point, in a
                        straight line, with a speed cap and a small floor so it never stalls.
                        Warning damping is applied through speed_scale.

        Args:
            target      (tuple):            (x, y, z) in base_link
            cap         (float):            Largest tool speed in m/s
            tol         (float):            Distance in m inside which the move is done

        Returns:
            arrived     (bool):             True once inside the tolerance (zero is commanded)
        '''

        error = [target[axis] - self.tcp_pos[axis] for axis in range(3)]
        distance = math.sqrt(sum(component * component for component in error))

        if distance <= tol:
            self.publish_twist((0.0, 0.0, 0.0))
            return True

        speed = min(cap, max(approach_kp * distance, min_speed_mps)) * self.speed_scale
        self.publish_twist(tuple(component / distance * speed for component in error))
        return False

    def drive_carrying(self, target, cap, tol, now, elapsed):
        '''
        Description:    drive_to for the phases that carry an ore. Also watches the force and
                        sends the run back to picking if the ore has fallen off.

        Args:
            target      (tuple):            (x, y, z) in base_link
            cap         (float):            Largest tool speed in m/s
            tol         (float):            Distance in m inside which the move is done
            now         (float):            Simulated time in seconds
            elapsed     (float):            Seconds spent in the current phase

        Returns:
            arrived     (bool):             True once inside the tolerance
        '''

        if self.drive_to(target, cap, tol):
            return True
        if self.ore_lost_in_transit(now, elapsed):
            self.lost_ore()
        return False

    ############ Protective stop handling ############

    def handle_latch(self, now):
        '''
        Description:    The arm is latched. Streams zero, calls unlock_protective_stop until
                        the critical code clears, and remembers where the run was.

        Args:
            now         (float):            Simulated time in seconds

        Returns:
        '''

        if not self.latch_active:
            self.latch_active = True
            self.latch_count += 1
            self.phase_at_latch = self.phase
            self.unlock_future = None
            self.unlock_t = 0.0
            self.get_logger().error(
                f'protective stop {self.arm_status} in phase {self.phase} (#{self.latch_count}) '
                f'tool at {self.tool_position_text()}')

        self.publish_zero()

        # wait for the reply of an unlock call already sent
        if self.unlock_future is not None:
            if self.unlock_future.done():
                try:
                    result = self.unlock_future.result()
                    self.get_logger().info(f'unlock reply: {result.success if result else None}')
                except Exception as error:
                    self.get_logger().warn(f'unlock call failed: {error}')
                self.unlock_future = None
                self.unlock_t = now
            return

        if now - self.unlock_t >= unlock_retry_s and self.unlock_cli.service_is_ready():
            self.unlock_future = self.unlock_cli.call_async(Trigger.Request())

    def resume_after_latch(self):
        '''
        Description:    The critical code has cleared. Picks where to carry on from: setup
                        phases resume as they were, an ore not yet held is released and
                        retried, a held ore is taken on to its container, and a drop in
                        progress goes straight to the retreat. The first thing done is a
                        short move up and away.

        Args:

        Returns:
        '''

        if self.latch_count > max_latches:
            self.get_logger().error('too many protective stops, ending the run')
            self.set_magnet(False)
            self.set_phase('FINISHED')
            return

        if self.phase_at_latch in setup_phases:
            self.set_phase(self.phase_at_latch)
            return

        if self.phase_at_latch in pick_phases:
            if self.current is not None:
                self.count_attempt()
            self.set_magnet(False)
            self.resume_phase = 'PICK_SELECT'
        elif self.phase_at_latch in carry_phases:
            self.resume_phase = 'TRANSIT_UP'
        else:
            self.resume_phase = 'RETREAT'

        self.set_phase('RECOVER')

    ############ Main state machine ############

    def process_manipulation(self):
        '''
        Description:    Timer callback that runs the whole task. It first deals with anything
                        that overrides the normal flow (a protective stop, a controller switch,
                        a magnet call) and then runs the handler of the current phase.

        Args:

        Returns:
        '''

        if self.joint_angles is None or self.arm_status is None or self.tcp_pos is None:
            return

        now = self.now_s()
        if self.phase_t0 is None:
            self.phase_t0 = now

        # protective stop: unlock and carry on
        if status_latch_range[0] <= self.arm_status < status_latch_range[1]:
            self.handle_latch(now)
            return
        if self.latch_active:
            self.latch_active = False
            self.resume_after_latch()

        if self.switch_future is not None:
            self.finish_controller_switch()
            return

        if self.magnet_busy():
            self.publish_zero()
            return

        # slow down while the arm warns about a joint limit or a singularity, recover when clear
        if self.arm_status in status_warning_codes:
            self.speed_scale = max(damp_floor, self.speed_scale * damp_factor)
        elif self.arm_status == status_clear:
            self.speed_scale = min(1.0, self.speed_scale + recover_step)

        handler = self.phase_handlers.get(self.phase)
        if handler is not None:
            handler(now, now - self.phase_t0)

    ############ Phases: setup ############

    def phase_to_joint(self, now, elapsed):
        '''
        Description:    Asks for the joint-jog controller so the arm can be unfolded.

        Args:
            now         (float):            Simulated time in seconds
            elapsed     (float):            Seconds spent in this phase

        Returns:
        '''

        self.switch_controller_async('joint')

    def phase_unfold(self, now, elapsed):
        '''
        Description:    Drives every joint to the unfold pose with a capped proportional
                        velocity.

        Args:
            now         (float):            Simulated time in seconds
            elapsed     (float):            Seconds spent in this phase

        Returns:
        '''

        errors = [open_pose[joint] - self.joint_angles[index] for index, joint in enumerate(joint_names)]

        if max(abs(error) for error in errors) <= joint_tolerance:
            self.publish_joint_velocities([0.0] * 6)
            self.get_logger().info('unfold complete, back to end-effector servoing')
            self.set_phase('TO_TWIST')
            return

        velocities = [max(-unfold_speed_cap, min(unfold_speed_cap, unfold_kp * error)) for error in errors]
        self.publish_joint_velocities(velocities)

    def phase_to_twist(self, now, elapsed):
        '''
        Description:    Asks for the end-effector twist controller again.

        Args:
            now         (float):            Simulated time in seconds
            elapsed     (float):            Seconds spent in this phase

        Returns:
        '''

        self.switch_controller_async('twist')

    def phase_scan(self, now, elapsed):
        '''
        Description:    Holds still and collects the ore transforms until every ore has been
                        seen (or the scan times out), then stores the median of each.

        Args:
            now         (float):            Simulated time in seconds
            elapsed     (float):            Seconds spent in this phase

        Returns:
        '''

        self.publish_twist((0.0, 0.0, 0.0))
        for name, position in self.read_ore_frames().items():
            self.scan_samples.setdefault(name, []).append(position)

        # wait for the tilt correction to level the magnet face before anything is picked
        level = self.tilt_rad() <= tilt_scan_ok or self.tilt_rad() > tilt_max_fix
        enough = len(self.scan_samples) >= expected_ores and elapsed >= scan_min_s and level
        timed_out = elapsed >= scan_timeout_s and len(self.scan_samples) >= 1
        if not (enough or timed_out):
            return

        self.get_logger().info(f'tool tilt {math.degrees(self.tilt_rad()):.1f} deg')
        for name, samples in self.scan_samples.items():
            self.ores[name] = self.median_position(samples)
        self.get_logger().info(
            'ores found: ' + ', '.join(
                f'{name} ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f})' for name, p in self.ores.items()))
        self.set_phase('PICK_SELECT')

    def phase_finished(self, now, elapsed):
        '''
        Description:    Holds the arm still and marks the node as finished, so main() can
                        shut it down.

        Args:
            now         (float):            Simulated time in seconds
            elapsed     (float):            Seconds spent in this phase

        Returns:
        '''

        self.publish_zero()
        if not self.finished:
            self.finished = True
            self.get_logger().info(f'task finished, sorted: {sorted(self.done)}; shutting down')

    ############ Phases: picking ############

    def phase_pick_select(self, now, elapsed):
        '''
        Description:    Refreshes the ore positions and chooses the unfinished ore nearest
                        the tool. Ends the run when none is left.

        Args:
            now         (float):            Simulated time in seconds
            elapsed     (float):            Seconds spent in this phase

        Returns:
        '''

        self.publish_twist((0.0, 0.0, 0.0))

        for name, position in self.read_ore_frames().items():
            if name not in self.done:
                self.ores[name] = list(position)

        candidates = [name for name in self.ores
                      if name not in self.done and self.attempts.get(name, 0) < max_attempts]
        if not candidates:
            self.get_logger().info(f'no ores left to handle, done: {sorted(self.done)}')
            self.set_phase('FINISHED')
            return

        self.current = min(candidates, key=lambda name: math.hypot(
            self.ores[name][0] - self.tcp_pos[0], self.ores[name][1] - self.tcp_pos[1]))
        self.refined_once = False
        self.magnet_on_sent = False
        self.set_phase('RAISE')

    def phase_raise(self, now, elapsed):
        '''
        Description:    Climbs to the transit height at the current position, then decides
                        whether the way to the ore needs a via point.

        Args:
            now         (float):            Simulated time in seconds
            elapsed     (float):            Seconds spent in this phase

        Returns:
        '''

        x, y = self.tcp_pos[0], self.tcp_pos[1]
        if self.drive_to((x, y, transit_height(x, y)), transit_speed, waypoint_tol_m):
            ore = self.current_ore()
            self.via_goal = self.plan_via((ore[0], ore[1]))
            self.set_phase('VIA_A' if self.via_goal else 'ALIGN')

    def phase_via_to_ore(self, now, elapsed):
        '''
        Description:    Passes through the via point, used only when the straight way to
                        the ore would come too close to the base.

        Args:
            now         (float):            Simulated time in seconds
            elapsed     (float):            Seconds spent in this phase

        Returns:
        '''

        if self.drive_to(self.via_goal, transit_speed, via_tol_m):
            self.set_phase('ALIGN')

    def phase_align(self, now, elapsed):
        '''
        Description:    Moves over the ore at the transit height for its distance.

        Args:
            now         (float):            Simulated time in seconds
            elapsed     (float):            Seconds spent in this phase

        Returns:
        '''

        ore = self.current_ore()
        if self.drive_to((ore[0], ore[1], transit_height(ore[0], ore[1])), transit_speed, align_tol_m):
            self.refine_samples = []
            self.set_phase('REFINE')

    def phase_refine(self, now, elapsed):
        '''
        Description:    Stands still above the ore and measures it again from close by. If
                        the new position is noticeably different, aligns once more.

        Args:
            now         (float):            Simulated time in seconds
            elapsed     (float):            Seconds spent in this phase

        Returns:
        '''

        self.publish_twist((0.0, 0.0, 0.0))

        fresh = self.read_ore_frames().get(self.current)
        if fresh is not None:
            self.refine_samples.append(fresh)
        if elapsed < refine_s:
            return

        if len(self.refine_samples) >= refine_min_samples:
            ore = self.current_ore()
            refined = self.median_position(self.refine_samples)
            moved = math.hypot(refined[0] - ore[0], refined[1] - ore[1])
            self.ores[self.current] = refined
            if moved > refine_move_m and not self.refined_once:
                self.refined_once = True
                self.set_phase('ALIGN')
                return

        self.set_phase('DESCEND_FAST')

    def phase_descend_fast(self, now, elapsed):
        '''
        Description:    Descends quickly to just above the ore's top face.

        Args:
            now         (float):            Simulated time in seconds
            elapsed     (float):            Seconds spent in this phase

        Returns:
        '''

        ore = self.current_ore()
        if self.drive_to((ore[0], ore[1], ore[2] + fast_above_m), fast_descent_speed, align_tol_m):
            self.set_phase('DESCEND_SLOW')

    def phase_descend_slow(self, now, elapsed):
        '''
        Description:    Creeps down onto the ore. The magnet is switched on just above the
                        top face, and the descent stops on contact (force), on reaching
                        the aim point, or after too much travel.

        Args:
            now         (float):            Simulated time in seconds
            elapsed     (float):            Seconds spent in this phase

        Returns:
        '''

        ore = self.current_ore()
        top = ore[2]
        height = self.tcp_pos[2]

        if not self.magnet_on_sent and height <= top + magnet_on_above_m:
            self.magnet_on_sent = True
            self.set_magnet(True)
            self.publish_twist((0.0, 0.0, 0.0))
            return

        force = self.mean_force(press_window)
        pressed = force is not None and force >= press_force_n
        arrived = self.drive_to((ore[0], ore[1], top - contact_below_m), slow_descent_speed, contact_tol_m)

        if pressed or arrived or height < top - overtravel_limit_m:
            self.publish_twist((0.0, 0.0, 0.0))
            if not self.magnet_on_sent:
                self.magnet_on_sent = True
                self.set_magnet(True)
            self.get_logger().info(
                f'contact at z={height:.3f}, ore top {top:.3f}, tilt {math.degrees(self.tilt_rad()):.1f} deg')
            self.set_phase('DWELL')

    def phase_dwell(self, now, elapsed):
        '''
        Description:    Waits on the ore with the magnet on so the hold can build up.

        Args:
            now         (float):            Simulated time in seconds
            elapsed     (float):            Seconds spent in this phase

        Returns:
        '''

        self.publish_twist((0.0, 0.0, 0.0))
        if elapsed >= dwell_s:
            self.set_phase('LIFT')

    def phase_lift(self, now, elapsed):
        '''
        Description:    Lifts the ore straight up a short way.

        Args:
            now         (float):            Simulated time in seconds
            elapsed     (float):            Seconds spent in this phase

        Returns:
        '''

        ore = self.current_ore()
        if self.drive_to((self.tcp_pos[0], self.tcp_pos[1], ore[2] + hover_above_m), lift_speed, lift_tol_m):
            self.set_phase('VERIFY')

    def phase_verify(self, now, elapsed):
        '''
        Description:    Checks on the force reading that the ore really is on the magnet.
                        If it is not, the magnet is released and the pick is retried.

        Args:
            now         (float):            Simulated time in seconds
            elapsed     (float):            Seconds spent in this phase

        Returns:
        '''

        self.publish_twist((0.0, 0.0, 0.0))
        if elapsed < verify_s:
            return

        mean = self.mean_force(verify_window)
        self.get_logger().info(f'force after lift: {mean}')
        if mean is not None and mean >= hold_force_min_n:
            self.set_phase('TRANSIT_UP')
            return

        self.get_logger().warn(f'{self.current}: pick failed, releasing')
        self.count_attempt()
        self.set_magnet(False)
        self.set_phase('RETRY_WAIT')

    def phase_retry_wait(self, now, elapsed):
        '''
        Description:    Waits for the magnet to let go, then chooses an ore again.

        Args:
            now         (float):            Simulated time in seconds
            elapsed     (float):            Seconds spent in this phase

        Returns:
        '''

        self.publish_twist((0.0, 0.0, 0.0))
        if elapsed >= release_s:
            self.set_phase('PICK_SELECT')

    ############ Phases: carrying and dropping ############

    def phase_transit_up(self, now, elapsed):
        '''
        Description:    Climbs with the ore to the transit height, then decides whether the
                        way to the container needs a via point.

        Args:
            now         (float):            Simulated time in seconds
            elapsed     (float):            Seconds spent in this phase

        Returns:
        '''

        x, y = self.tcp_pos[0], self.tcp_pos[1]
        if self.drive_carrying((x, y, transit_height(x, y)), lift_speed, waypoint_tol_m, now, elapsed):
            container = self.current_container()
            self.via_goal = self.plan_via(container)
            self.set_phase('VIA_C' if self.via_goal else 'ALIGN_C')

    def phase_via_to_container(self, now, elapsed):
        '''
        Description:    Passes through the via point with the ore, used only when the
                        straight way would come too close to the base.

        Args:
            now         (float):            Simulated time in seconds
            elapsed     (float):            Seconds spent in this phase

        Returns:
        '''

        if self.drive_carrying(self.via_goal, transit_speed, via_tol_m, now, elapsed):
            self.set_phase('ALIGN_C')

    def phase_align_container(self, now, elapsed):
        '''
        Description:    Moves over the container for this kind of ore, at the approach height.

        Args:
            now         (float):            Simulated time in seconds
            elapsed     (float):            Seconds spent in this phase

        Returns:
        '''

        container = self.current_container()
        approach = (container[0], container[1], approach_z[self.kind_of(self.current)])
        if self.drive_carrying(approach, transit_speed, waypoint_tol_m, now, elapsed):
            self.set_phase('DESCEND_C')

    def phase_descend_container(self, now, elapsed):
        '''
        Description:    Lowers the ore into the container to the drop height and releases it.

        Args:
            now         (float):            Simulated time in seconds
            elapsed     (float):            Seconds spent in this phase

        Returns:
        '''

        container = self.current_container()
        if self.drive_carrying((container[0], container[1], drop_z), fast_descent_speed,
                               drop_tol_m, now, elapsed):
            self.set_magnet(False)
            self.set_phase('RELEASE')

    def phase_release(self, now, elapsed):
        '''
        Description:    Waits for the ore to fall, then records it as sorted.

        Args:
            now         (float):            Simulated time in seconds
            elapsed     (float):            Seconds spent in this phase

        Returns:
        '''

        self.publish_twist((0.0, 0.0, 0.0))
        if elapsed >= release_s:
            self.done.add(self.current)
            self.get_logger().info(f'{self.current} dropped, done: {sorted(self.done)}')
            self.set_phase('RETREAT')

    def phase_retreat(self, now, elapsed):
        '''
        Description:    Goes up and in towards the base after a drop, because straight up
                        from the far container is out of reach.

        Args:
            now         (float):            Simulated time in seconds
            elapsed     (float):            Seconds spent in this phase

        Returns:
        '''

        container = self.current_container()
        radius = math.hypot(container[0], container[1])
        scale = min(1.0, retreat_radius_m / radius)
        if self.drive_to((container[0] * scale, container[1] * scale, transit_z), transit_speed, via_tol_m):
            self.set_phase('PICK_SELECT')

    def phase_recover(self, now, elapsed):
        '''
        Description:    After an unlock, moves straight up and away for a moment, then
                        resumes from the phase chosen by resume_after_latch. A carried ore
                        that is no longer on the magnet is treated as lost.

        Args:
            now         (float):            Simulated time in seconds
            elapsed     (float):            Seconds spent in this phase

        Returns:
        '''

        self.publish_twist((0.0, 0.0, recover_speed))
        if elapsed < recover_s:
            return

        self.publish_twist((0.0, 0.0, 0.0))
        if self.resume_phase == 'TRANSIT_UP' and not self.holding():
            self.lost_ore()
        else:
            self.set_phase(self.resume_phase)

    def lost_ore(self):
        '''
        Description:    The force reading says the ore fell off the magnet on the way.
                        Releases the magnet, counts an attempt, and goes to pick again.

        Args:

        Returns:
        '''

        self.get_logger().warn(f'{self.current}: lost in transit')
        self.count_attempt()
        self.set_magnet(False)
        self.set_phase('RETRY_WAIT')


##################### FUNCTION DEFINITION #######################

def transit_height(x, y):
    '''
    Description:    Tool height for a sideways move at (x, y). The arm is stretched when
                    far from its base and cannot reach as high there, so the height drops
                    with the distance, down to transit_z_min.

    Args:
        x           (float):    Tool x in base_link
        y           (float):    Tool y in base_link

    Returns:
        height      (float):    Tool z in base_link, between transit_z_min and transit_z
    '''

    radius = math.hypot(x, y)
    drop = max(0.0, radius - full_reach_radius_m) / reach_slope_m
    return min(transit_z, max(transit_z_min, transit_z - drop))


def main():
    '''
    Description:    Main function which creates a ROS node and spins around for the
                    arm_manipulation class to perform its task, until the task is finished
    '''

    rclpy.init(args=sys.argv)

    arm_manipulation_class = arm_manipulation()         # creating a new object for class 'arm_manipulation'
    arm_manipulation_class.get_logger().info('Node created: Task 2A manipulation process')

    try:
        while rclpy.ok() and not arm_manipulation_class.finished:
            rclpy.spin_once(arm_manipulation_class, timeout_sec=0.1)

        # let a few zero commands go out so the arm is left holding still
        if arm_manipulation_class.finished:
            for _ in range(5):
                arm_manipulation_class.publish_zero()
                rclpy.spin_once(arm_manipulation_class, timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
    finally:
        arm_manipulation_class.destroy_node()           # destroy node after spin ends
        if rclpy.ok():
            rclpy.shutdown()                            # shutdown process


if __name__ == '__main__':

    main()