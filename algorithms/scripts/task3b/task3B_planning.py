#!/usr/bin/env python3


'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  This script should be used to implement Task 3B of StrataCobot (SC) Theme (eYRC 2026-27).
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
# Filename:		    task3B_planning.py
# Functions:
#			        yaw_from_quaternion, wrap_angle, main
# Nodes:		    Publishing Topics  - [ /ebot_path, /handover/ebot_ready ]
#                   Subscribing Topics - [ /map, /odom, /handover/package_removed ]
#                   Service Clients    - [ /spawn_ore_package ]


################### IMPORT MODULES #######################

import rclpy
import sys
import math
import heapq
import numpy as np
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSHistoryPolicy, QoSReliabilityPolicy, QoSDurabilityPolicy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from std_msgs.msg import Bool
from std_srvs.srv import Trigger


##################### TASK CONSTANTS #######################

# The map is published ONCE, as the world loads, and held for late subscribers.
map_topic = '/map'

# The follower reads the path from here, with the same held-message QoS.
path_topic = '/ebot_path'

odom_topic = '/odom'
spawn_service = '/spawn_ore_package'

# Handover signals between the eBot nodes and the arm nodes, both held for late subscribers.
# ready_topic:   this node says the eBot stands still beside the arm with the package on its deck.
# removed_topic: the arm node says the package is off the deck, so the eBot may drive home.
ready_topic = '/handover/ebot_ready'
removed_topic = '/handover/package_removed'

# Every pose in the path, and the path itself, is in this frame.
map_frame = 'map'

# The points of the run: (x, y) in metres and yaw in radians, in the map frame.
# At the ore drop pose and the handover pose either yaw, 0.0 or 3.14, is valid.
home_pose = (0.0, 0.0, 0.0)
ore_drop_pose = (6.0, 1.9, 0.0)

# handover_pose: where the eBot stops beside the arm so the arm can reach the package on its deck.
#                This is the Task 2B arm pose. It still has to be confirmed in simulation
#                (reach, no contact with the arm cell, the package inside the camera view).
handover_pose = (0.0, 1.9, 0.0)

# The legs, as (start, end) of each, in the order they are driven.
# Every pose faces east (yaw 0.0), so the follower drives leg 2 in reverse instead of turning round.
steps = [
    (home_pose, ore_drop_pose),                     # leg 1: then request the ore package
    (ore_drop_pose, handover_pose),                 # leg 2: then wait for the arm to take the package
    (handover_pose, home_pose),                     # leg 3: only after the package is off the deck
]

# robot_radius_m: radius of the circle around the whole chassis (half the diagonal of 0.62 x 0.49)
robot_radius_m = math.hypot(0.31, 0.245)

# clearance_options_m: distances (m) the centre of the eBot can be asked to keep from a rock surface.
#                      A path is planned for each, so a tight arena still gets one.
clearance_options_m = (0.60, 0.55, 0.50, 0.45, 0.42, 0.40)

# preferred_min_clearance_m: only paths with at least this clearance are picked from, unless none exist
preferred_min_clearance_m = 0.40

# length_tolerance: the path with the most clearance is used, as long as it is no more than this
#                   fraction longer than the shortest one. EP is scored on length, so a big
#                   detour is not worth a bit more room.
length_tolerance = 0.005

# plan_resolution_m: cell size the search runs on. The map is 5 mm per cell, too fine to search
#                    in Python, so clearance is worked out on the full map and then sampled
#                    onto this coarser grid.
plan_resolution_m = 0.025

# soft_extra_m / soft_weight: past the hard clearance, cells cost more for another soft_extra_m,
#                             so the path stays in open space when that is cheap.
soft_extra_m = 0.30
soft_weight = 0.3

# endpoint_free_radius_m / endpoint_min_clearance_m: near the start and end poses the clearance is
#                       relaxed to the size of the chassis, so a rock close to either pose
#                       cannot make it unplannable.
endpoint_free_radius_m = 0.70
endpoint_min_clearance_m = robot_radius_m - 0.03

# densify_step_m: gap between poses in the published path
densify_step_m = 0.20

# Step sequencing thresholds.
# Task 3B odometry is noisy, so standing still is judged on an average over the last
# still_window odometry messages instead of on one message.
still_speed_mps = 0.05                  # average |linear speed| below this counts as standing still
still_turn_rps = 0.08                   # average |turn rate| below this counts as standing still
still_window = 25                       # odometry messages averaged (about 0.5 s at 50 Hz)
still_hold_s = 1.0                      # how long it has to stay still before it counts as stopped
pose_window = 25                        # odometry messages averaged for the end-of-leg pose check
left_start_m = 0.5                      # how far from the start it must get before a leg can finish
end_position_tol_m = 0.25               # inside the 0.3 m the task allows
end_yaw_tol_rad = 0.11                  # inside the 0.15 rad the task allows
spawn_retry_s = 1.5                     # gap between /spawn_ore_package attempts
package_settle_s = 2.0                  # wait after a successful spawn for the package to land
plan_retry_s = 2.0                      # gap between planning attempts when a leg has no path


##################### FUNCTION DEFINITIONS #####################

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


def wrap_angle(angle):
    '''
    Description:    Wraps an angle into the range -pi to pi.

    Args:
        angle       (float):        Angle in radians

    Returns:
        wrapped     (float):        The same angle between -pi and pi
    '''

    return math.atan2(math.sin(angle), math.cos(angle))


##################### CLASS DEFINITION #####################

class ebot_planner(Node):
    '''
    ___CLASS___

    Description:    Class which serves the purpose to read the map, plan a path for each
                    leg of the run, publish it on /ebot_path, request the ore package at
                    the end of leg 1, and hold the eBot beside the arm until the arm says
                    the package is off the deck. Stillness and end-of-leg checks use
                    averaged odometry so noisy readings do not stall the sequence.
    '''

    def __init__(self):
        '''
        Description:    Initialization of class ebot_planner
        '''

        # use_sim_time is set here so the node runs on the simulation clock
        # however it is started
        super().__init__(                                                               # registering node
            'ebot_planner_node',
            parameter_overrides=[rclpy.parameter.Parameter(
                'use_sim_time', rclpy.Parameter.Type.BOOL, True)])

        # a held message: the publisher keeps it and gives it to anyone who subscribes later
        latched = QoSProfile(
            depth=1,
            history=QoSHistoryPolicy.KEEP_LAST,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)

        ############ Topic SUBSCRIPTIONS ############

        self.map_sub = self.create_subscription(OccupancyGrid, map_topic, self.mapcb, latched)
        self.odom_sub = self.create_subscription(Odometry, odom_topic, self.odomcb, 10)
        self.removed_sub = self.create_subscription(Bool, removed_topic, self.removedcb, latched)

        ############ Topic PUBLISHERS ############

        self.path_pub = self.create_publisher(Path, path_topic, latched)                # the follower drives what is published here
        self.ready_pub = self.create_publisher(Bool, ready_topic, latched)              # tells the arm the eBot is waiting beside it

        ############ Service CLIENTS ############

        self.spawn_client = self.create_client(Trigger, spawn_service)                  # drops the ore package onto the eBot

        ############ Constructor VARIABLES/OBJECTS ############

        plan_rate = 0.1                                                                 # rate of time to run one planning cycle (seconds)
        self.timer = self.create_timer(plan_rate, self.process_planning)                # creating a timer based function which gets called on every 0.1 seconds (as defined by 'plan_rate' variable)

        self.grid = None                                                                # the map (from mapcb())
        self.odom = None                                                                # where the base is (from odomcb())
        self.step = 0                                                                   # which leg of the run is next (index into 'steps')

        self.fine_occupied = None                                                       # full resolution map, True where there is a rock (from mapcb())
        self.fine_resolution = 0.005                                                    # metres per cell of the full resolution map (from mapcb())
        self.clearance = None                                                           # planning grid: metres from each cell centre to the nearest rock surface, map edge included (from mapcb())
        self.cell_x = None                                                              # world x of each planning column centre (from mapcb())
        self.cell_y = None                                                              # world y of each planning row centre (from mapcb())
        self.resolution = 0.05                                                          # metres per planning cell (from mapcb())
        self.origin_x = 0.0                                                             # world x of the grid corner (from mapcb())
        self.origin_y = 0.0                                                             # world y of the grid corner (from mapcb())

        self.speed = (0.0, 0.0)                                                         # (linear, angular) speed of the base (from odomcb())
        self.speed_history = []                                                         # last still_window (|linear|, |angular|) speeds (from odomcb())
        self.pose_history = []                                                          # last pose_window (x, y, yaw) poses (from odomcb())
        self.state = 'PLAN'                                                             # PLAN, FOLLOW, REQUEST, WAIT_PACKAGE, HANDOVER or DONE
        self.left_start = False                                                         # True once the eBot has driven away from the start of the leg
        self.still_since = None                                                         # time the eBot became still, None while it moves
        self.spawn_inflight = False                                                     # True while a /spawn_ore_package call has no reply yet
        self.package_spawned = False                                                    # True once the service reported success
        self.package_time = 0.0                                                         # time of the successful spawn
        self.last_spawn_try = -1e9                                                      # time of the last /spawn_ore_package call
        self.last_plan_try = -1e9                                                       # time of the last planning attempt for the current leg
        self.last_preplan_try = -1e9                                                    # time of the last attempt to plan a later leg ahead of time

        self.plans = {}                                                                 # {leg index: [(x, y), ...]} paths planned ahead while the eBot drives or waits
        self.package_removed = False                                                    # True once the arm says the package is off the deck (from removedcb())

    def now_s(self):
        '''
        Description:    Current simulation time in seconds.

        Args:

        Returns:
            seconds     (float):    Simulation time
        '''

        return self.get_clock().now().nanoseconds / 1e9

    def removedcb(self, data):
        '''
        Description:    Callback function for the package removed signal from the arm.

        Args:
            data (Bool):    True once the package has been lifted off the eBot's deck

        Returns:
        '''

        if data.data and not self.package_removed:
            self.package_removed = True
            self.get_logger().info('Arm reports the package is off the deck')

    def mapcb(self, data):
        '''
        Description:    Callback function for the map topic.
                        Use this function to receive the occupancy grid of the arena.

        Args:
            data (OccupancyGrid):    The arena, one value per cell

        Returns:
        '''

        # the map is latched and the rocks never move, so only the first one is used
        if self.grid is not None:
            return

        width = data.info.width
        height = data.info.height
        resolution = data.info.resolution

        # row-major, value = data[row * width + col]. Anything that is not clearly free counts as a rock
        values = np.asarray(data.data, dtype=np.int16).reshape(height, width)
        occupied = (values >= 50) | (values < 0)

        self.origin_x = data.info.origin.position.x
        self.origin_y = data.info.origin.position.y
        self.fine_occupied = occupied
        self.fine_resolution = resolution

        # block = map cells in one planning cell, 5 for a 5 mm map searched at 2.5 cm
        block = max(1, int(round(plan_resolution_m / resolution)))
        extra_rows = (-height) % block
        extra_cols = (-width) % block

        # a ring of rock around the grid makes the edge of the map an obstacle too
        padded = np.pad(occupied, ((1, 1 + extra_rows), (1, 1 + extra_cols)), constant_values=True)
        distance = self.distance_to_rocks(padded, resolution, block)

        if distance.shape == padded.shape:
            # distances worked out on the full map, read at the centre of each planning cell
            distance = distance[1:-1, 1:-1]
            half = block // 2
            clearance = distance[half::block, half::block]
            clearance = np.maximum(clearance - 0.5 * resolution, 0.0)                   # centre to centre becomes centre to surface
        else:
            # no scipy, so distance_to_rocks already worked on the coarse grid
            clearance = np.maximum(distance[1:-1, 1:-1] - 0.5 * resolution * block, 0.0)

        self.resolution = resolution * block
        self.clearance = clearance
        rows, cols = clearance.shape
        self.cell_x = self.origin_x + (np.arange(cols) + 0.5) * self.resolution
        self.cell_y = self.origin_y + (np.arange(rows) + 0.5) * self.resolution

        self.grid = data
        self.get_logger().info(
            f'Map received: {width} x {height} cells at {resolution:.3f} m/cell, '
            f'origin ({self.origin_x:.2f}, {self.origin_y:.2f}), {int(occupied.sum())} rock cells; '
            f'planning on {cols} x {rows} cells at {self.resolution:.3f} m/cell')

    def distance_to_rocks(self, occupied, resolution, block):
        '''
        Description:    Distance in metres from every cell to the nearest rock cell. Uses
                        scipy on the full map when it is installed. Without it the map is
                        shrunk by 'block' first (a coarse cell is a rock if any cell in it
                        is) and a two pass chamfer transform runs on that.

        Args:
            occupied    (ndarray):  True where there is a rock
            resolution  (float):    Size of one cell in metres
            block       (int):      Map cells in one planning cell

        Returns:
            distance    (ndarray):  Same shape as occupied (shrunk shape without scipy), 0 on the rocks
        '''

        try:
            from scipy.ndimage import distance_transform_edt
            return distance_transform_edt(~occupied) * resolution
        except ImportError:
            pass

        if block > 1:
            rows, cols = occupied.shape
            kept_rows, kept_cols = (rows // block) * block, (cols // block) * block
            occupied = occupied[:kept_rows, :kept_cols].reshape(
                kept_rows // block, block, kept_cols // block, block).any(axis=(1, 3))
            occupied = np.pad(occupied, 1, constant_values=True)
            resolution = resolution * block

        height, width = occupied.shape
        diagonal = math.sqrt(2.0)
        cell_distance = np.where(occupied, 0.0, 1e9).tolist()

        # forward pass, top left to bottom right
        for row in range(height):
            for col in range(width):
                best = cell_distance[row][col]
                if row > 0:
                    best = min(best, cell_distance[row - 1][col] + 1.0)
                    if col > 0:
                        best = min(best, cell_distance[row - 1][col - 1] + diagonal)
                    if col < width - 1:
                        best = min(best, cell_distance[row - 1][col + 1] + diagonal)
                if col > 0:
                    best = min(best, cell_distance[row][col - 1] + 1.0)
                cell_distance[row][col] = best

        # backward pass, bottom right to top left
        for row in range(height - 1, -1, -1):
            for col in range(width - 1, -1, -1):
                best = cell_distance[row][col]
                if row < height - 1:
                    best = min(best, cell_distance[row + 1][col] + 1.0)
                    if col > 0:
                        best = min(best, cell_distance[row + 1][col - 1] + diagonal)
                    if col < width - 1:
                        best = min(best, cell_distance[row + 1][col + 1] + diagonal)
                if col < width - 1:
                    best = min(best, cell_distance[row][col + 1] + 1.0)
                cell_distance[row][col] = best

        return np.asarray(cell_distance) * resolution

    def odomcb(self, data):
        '''
        Description:    Callback function for the odometry topic.
                        Use this function to receive where the base currently is. Also
                        keeps the last few speeds and poses so noisy readings can be averaged.

        Args:
            data (Odometry):    Pose and velocity of the base

        Returns:
        '''

        position = data.pose.pose.position
        yaw = yaw_from_quaternion(data.pose.pose.orientation)

        self.odom = (position.x, position.y, yaw)
        self.speed = (data.twist.twist.linear.x, data.twist.twist.angular.z)

        # rolling windows for the stillness and end-of-leg checks
        self.speed_history.append((abs(self.speed[0]), abs(self.speed[1])))
        if len(self.speed_history) > still_window:
            self.speed_history.pop(0)

        self.pose_history.append(self.odom)
        if len(self.pose_history) > pose_window:
            self.pose_history.pop(0)

    def mean_pose(self):
        '''
        Description:    Average of the last few odometry poses. The yaw is averaged on the
                        circle, so a heading near +-3.14 does not average to zero.

        Args:

        Returns:
            pose        (tuple):    (x, y, yaw) averaged over the window
        '''

        count = len(self.pose_history)
        mean_x = sum(pose[0] for pose in self.pose_history) / count
        mean_y = sum(pose[1] for pose in self.pose_history) / count
        mean_yaw = math.atan2(sum(math.sin(pose[2]) for pose in self.pose_history),
                              sum(math.cos(pose[2]) for pose in self.pose_history))
        return mean_x, mean_y, mean_yaw

    def world_to_cell(self, x, y):
        '''
        Description:    Converts a map coordinate to the (row, col) of the cell containing it.

        Args:
            x           (float):    World x in metres
            y           (float):    World y in metres

        Returns:
            cell        (tuple):    (row, col), which may lie outside the grid
        '''

        col = int(math.floor((x - self.origin_x) / self.resolution))
        row = int(math.floor((y - self.origin_y) / self.resolution))
        return row, col

    def cell_to_world(self, row, col):
        '''
        Description:    Converts a cell to the map coordinate of its centre.

        Args:
            row         (int):      Cell row
            col         (int):      Cell column

        Returns:
            point       (tuple):    (x, y) of the cell centre
        '''

        return (self.origin_x + (col + 0.5) * self.resolution,
                self.origin_y + (row + 0.5) * self.resolution)

    def line_clear(self, from_point, to_point, free):
        '''
        Description:    Checks that a straight line only passes through free cells.

        Args:
            from_point  (tuple):    (x, y) where the line starts
            to_point    (tuple):    (x, y) where the line ends
            free        (ndarray):  True where a cell may be used

        Returns:
            clear       (bool):     True if every sampled point lies on a free cell
        '''

        length = math.hypot(to_point[0] - from_point[0], to_point[1] - from_point[1])
        samples = max(2, int(length / (0.5 * self.resolution)) + 1)
        sample_x = np.linspace(from_point[0], to_point[0], samples)
        sample_y = np.linspace(from_point[1], to_point[1], samples)
        cols = np.floor((sample_x - self.origin_x) / self.resolution).astype(int)
        rows = np.floor((sample_y - self.origin_y) / self.resolution).astype(int)

        height, width = free.shape
        if (rows < 0).any() or (rows >= height).any() or (cols < 0).any() or (cols >= width).any():
            return False
        return bool(free[rows, cols].all())

    def search(self, start_cell, goal_cell, free, penalty):
        '''
        Description:    A* over the cells, 8-connected, with a soft penalty added to the
                        cost of entering a cell.

        Args:
            start_cell  (tuple):    (row, col) of the start
            goal_cell   (tuple):    (row, col) of the goal
            free        (ndarray):  True where a cell may be used
            penalty     (ndarray):  0 to 1, how much dearer each cell is to enter

        Returns:
            cells       (list):     [(row, col), ...] from start to goal, or None if the goal is walled off
        '''

        height, width = free.shape
        free_flat = free.ravel().tolist()
        penalty_flat = penalty.ravel().tolist()
        resolution = self.resolution
        diagonal = math.sqrt(2.0)
        moves = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                 (-1, -1, diagonal), (-1, 1, diagonal), (1, -1, diagonal), (1, 1, diagonal)]

        goal_row, goal_col = goal_cell
        goal = goal_row * width + goal_col
        start = start_cell[0] * width + start_cell[1]

        def heuristic(row, col):
            '''
            Description:    Octile distance from a cell to the goal. It never overestimates
                            on an 8-connected grid, so A* still finds the cheapest path.

            Args:
                row         (int):      Cell row
                col         (int):      Cell column

            Returns:
                estimate    (float):    Distance left to the goal in metres
            '''

            row_gap, col_gap = abs(row - goal_row), abs(col - goal_col)
            return resolution * (max(row_gap, col_gap) + (diagonal - 1.0) * min(row_gap, col_gap))

        cost = {start: 0.0}                         # cheapest known cost from the start to each cell
        came_from = {}                              # the cell each cell was reached from
        closed = set()                              # cells already expanded
        queue = [(heuristic(*start_cell), start)]

        while queue:
            _, current = heapq.heappop(queue)
            if current == goal:
                cells = [divmod(goal, width)]
                while cells[-1] != start_cell:
                    cells.append(divmod(came_from[current], width))
                    current = came_from[current]
                cells.reverse()
                return cells
            if current in closed:
                continue                            # an old copy of a cell that was already expanded
            closed.add(current)

            row, col = divmod(current, width)
            for row_step, col_step, length in moves:
                next_row, next_col = row + row_step, col + col_step
                if not (0 <= next_row < height and 0 <= next_col < width):
                    continue
                neighbour = next_row * width + next_col
                if neighbour in closed or not free_flat[neighbour]:
                    continue
                # do not squeeze a diagonal between two blocked cells
                if row_step and col_step and not (free_flat[row * width + next_col]
                                                  and free_flat[next_row * width + col]):
                    continue

                new_cost = cost[current] + length * resolution * (1.0 + soft_weight * penalty_flat[neighbour])
                if new_cost < cost.get(neighbour, float('inf')):
                    cost[neighbour] = new_cost
                    came_from[neighbour] = current
                    heapq.heappush(queue, (new_cost + heuristic(next_row, next_col), neighbour))

        return None

    def shortcut(self, points, free):
        '''
        Description:    Straightens the cell by cell route. From each kept point it jumps
                        to the farthest later point that can be reached along a clear line.

        Args:
            points      (list):     [(x, y), ...] one per cell, first and last exact
            free        (ndarray):  True where a cell may be used

        Returns:
            kept        (list):     The corner points only
        '''

        kept = [points[0]]
        anchor = 0
        while anchor < len(points) - 1:
            reach = len(points) - 1
            while reach > anchor + 1 and not self.line_clear(points[anchor], points[reach], free):
                reach -= 1
            kept.append(points[reach])
            anchor = reach
        return kept

    def densify(self, corners):
        '''
        Description:    Adds points along each straight run so the follower always has a
                        target close by. The length of the path does not change.

        Args:
            corners     (list):     [(x, y), ...] corner points

        Returns:
            points      (list):     The corners plus evenly spaced points between them
        '''

        points = [corners[0]]
        for segment_start, segment_end in zip(corners[:-1], corners[1:]):
            length = math.hypot(segment_end[0] - segment_start[0], segment_end[1] - segment_start[1])
            pieces = max(1, int(math.ceil(length / densify_step_m)))
            for piece in range(1, pieces + 1):
                fraction = piece / pieces
                points.append((segment_start[0] + fraction * (segment_end[0] - segment_start[0]),
                               segment_start[1] + fraction * (segment_end[1] - segment_start[1])))
        return points

    def plan_path(self, start, end):
        '''
        Description:    Plans a path from 'start' to 'end' that stays clear of every rock.

        Args:
            start (tuple):    (x, y, yaw) where the leg begins, in the map frame
            end (tuple):      (x, y, yaw) where the leg ends, in the map frame

        Returns:
            list:             [(x, y), ...] from 'start' to 'end', or None if no path was found
        '''

        start_cell = self.world_to_cell(start[0], start[1])
        goal_cell = self.world_to_cell(end[0], end[1])
        height, width = self.clearance.shape
        for row, col in (start_cell, goal_cell):
            if not (0 <= row < height and 0 <= col < width):
                self.get_logger().error('Start or end pose lies outside the map')
                return None

        # the area round the start and end poses gets the relaxed clearance, see endpoint_free_radius_m
        near_ends = np.zeros(self.clearance.shape, dtype=bool)
        for pose in (start, end):
            near_ends |= ((self.cell_x[None, :] - pose[0]) ** 2
                          + (self.cell_y[:, None] - pose[1]) ** 2) < endpoint_free_radius_m ** 2

        candidates = []                                                                 # (clearance, length, points) for every clearance that gave a valid path

        for required in clearance_options_m:
            free = self.clearance >= required
            free |= near_ends & (self.clearance >= endpoint_min_clearance_m)
            free[start_cell] = True
            free[goal_cell] = True
            penalty = np.clip((required + soft_extra_m - self.clearance) / soft_extra_m, 0.0, 1.0)

            cells = self.search(start_cell, goal_cell, free, penalty)
            if cells is None:
                self.get_logger().info(f'No path with {required:.2f} m clearance')
                continue

            # cell centres, but the two ends are the exact poses the task asks for
            points = [self.cell_to_world(row, col) for row, col in cells]
            points[0] = (start[0], start[1])
            points[-1] = (end[0], end[1])

            corners = self.shortcut(points, free)
            result = self.densify(corners)

            length = sum(math.hypot(second[0] - first[0], second[1] - first[1])
                         for first, second in zip(result[:-1], result[1:]))
            valid = not self.path_hits_rock(result)
            self.get_logger().info(
                f'Candidate: {len(result)} poses, {length:.2f} m, clearance {required:.2f} m, '
                f'crosses no rock: {valid}')
            if valid:
                candidates.append((required, length, result))

        if candidates:
            pool = [entry for entry in candidates if entry[0] >= preferred_min_clearance_m] or candidates
            shortest = min(entry[1] for entry in pool)
            # of the paths close to the shortest length, take the one with the most clearance
            acceptable = [entry for entry in pool if entry[1] <= shortest * (1.0 + length_tolerance)]
            clearance, length, result = max(acceptable)                                 # every clearance is different, so this is the largest one
            self.get_logger().info(
                f'Path chosen: {length:.2f} m at clearance {clearance:.2f} m '
                f'(shortest candidate {shortest:.2f} m)')
            return result

        # nothing worked, so log why
        self.get_logger().error(
            f'No path. Clearance at start {self.clearance[start_cell]:.2f} m, '
            f'at end {self.clearance[goal_cell]:.2f} m, '
            f'start cell {start_cell}, end cell {goal_cell}, grid {width} x {height}, '
            f'cells with at least 0.40 m clear: {int((self.clearance >= 0.40).sum())}')
        return None

    def path_hits_rock(self, points):
        '''
        Description:    Checks a path against the full resolution map, sampling every
                        cell along each segment. Leaving the map counts as a hit.

        Args:
            points      (list):     [(x, y), ...] the path

        Returns:
            hit         (bool):     True if any sample lies on a rock or off the map
        '''

        height, width = self.fine_occupied.shape
        for first, second in zip(points[:-1], points[1:]):
            length = math.hypot(second[0] - first[0], second[1] - first[1])
            samples = max(2, int(length / self.fine_resolution) + 1)
            sample_x = np.linspace(first[0], second[0], samples)
            sample_y = np.linspace(first[1], second[1], samples)
            cols = np.floor((sample_x - self.origin_x) / self.fine_resolution).astype(int)
            rows = np.floor((sample_y - self.origin_y) / self.fine_resolution).astype(int)
            if (rows < 0).any() or (rows >= height).any() or (cols < 0).any() or (cols >= width).any():
                return True
            if self.fine_occupied[rows, cols].any():
                return True
        return False

    def publish_path(self, points, start, end):
        '''
        Description:    Publishes 'points' on /ebot_path as a nav_msgs/Path.

        Args:
            points (list):    [(x, y), ...] as returned by plan_path()
            start (tuple):    (x, y, yaw) where the leg begins
            end (tuple):      (x, y, yaw) where the leg ends

        Returns:
        '''

        path = Path()
        path.header.frame_id = map_frame
        path.header.stamp = self.get_clock().now().to_msg()

        for index, (x, y) in enumerate(points):
            # first and last poses use the yaw of the leg, the ones between face along the path
            if index == 0:
                yaw = start[2]
            elif index == len(points) - 1:
                yaw = end[2]
            else:
                yaw = math.atan2(points[index + 1][1] - y, points[index + 1][0] - x)

            pose = PoseStamped()
            pose.header = path.header
            pose.pose.position.x = x
            pose.pose.position.y = y
            pose.pose.orientation.z = math.sin(yaw / 2.0)
            pose.pose.orientation.w = math.cos(yaw / 2.0)
            path.poses.append(pose)

        self.path_pub.publish(path)

    def request_ore_package(self):
        '''
        Description:    Calls /spawn_ore_package once the eBot stands still on the ore drop pose.

        Args:
        Returns:
        '''

        if not self.spawn_client.service_is_ready():
            self.get_logger().info('Waiting for /spawn_ore_package...', throttle_duration_sec=2.0)
            return

        # no waiting here, the reply comes back through the done callback
        future = self.spawn_client.call_async(Trigger.Request())
        future.add_done_callback(self.spawncb)
        self.spawn_inflight = True
        self.last_spawn_try = self.now_s()

    def spawncb(self, future):
        '''
        Description:    Done callback of the /spawn_ore_package call. Records whether the
                        package was dropped.

        Args:
            future      (Future):   The finished service call

        Returns:
        '''

        self.spawn_inflight = False
        try:
            result = future.result()
        except Exception as error:
            self.get_logger().error(f'/spawn_ore_package call failed: {error}')
            return

        self.get_logger().info(f'/spawn_ore_package: success={result.success} message="{result.message}"')
        if result.success:
            self.package_spawned = True
            self.package_time = self.now_s()

    def is_still(self):
        '''
        Description:    Whether the eBot has stayed still long enough to count as standing
                        still. The speeds are averaged over the last still_window odometry
                        messages, so sensor noise on a parked eBot does not count as motion.

        Args:

        Returns:
            still       (bool):     True after still_hold_s seconds without motion
        '''

        if len(self.speed_history) < still_window:
            self.still_since = None
            return False

        mean_linear = sum(speed[0] for speed in self.speed_history) / len(self.speed_history)
        mean_turn = sum(speed[1] for speed in self.speed_history) / len(self.speed_history)

        if mean_linear < still_speed_mps and mean_turn < still_turn_rps:
            if self.still_since is None:
                self.still_since = self.now_s()
            return self.now_s() - self.still_since >= still_hold_s

        self.still_since = None
        return False

    def step_finished(self, end):
        '''
        Description:    Whether the eBot has completed the current leg: it has left the
                        start and now stands still on the end pose. The pose is the average
                        of the last few odometry messages, to ride out noise.

        Args:
            end         (tuple):    (x, y, yaw) the leg ends at

        Returns:
            finished    (bool):     True when the leg is over
        '''

        x, y, yaw = self.mean_pose()
        start = steps[self.step][0]

        if math.hypot(x - start[0], y - start[1]) > left_start_m:
            self.left_start = True

        near = math.hypot(x - end[0], y - end[1]) < end_position_tol_m
        aligned = abs(wrap_angle(yaw - end[2])) < end_yaw_tol_rad
        still = self.is_still()                                                         # called on every cycle so the stillness timer keeps running

        return self.left_start and near and aligned and still

    def preplan(self):
        '''
        Description:    Plans one later leg ahead of time, while the eBot drives or waits, so
                        the path is ready the moment the eBot stands still at that leg's start.
                        Nothing is published here. The map never changes during a run, so a
                        path planned now is as good as one planned later.

        Args:

        Returns:
        '''

        if self.now_s() - self.last_preplan_try < plan_retry_s:
            return

        for index in range(self.step + 1, len(steps)):
            if index in self.plans:
                continue
            self.last_preplan_try = self.now_s()
            start, end = steps[index]
            points = self.plan_path(start, end)
            if points is not None:
                self.plans[index] = points
                self.get_logger().info(f'Leg {index + 1}: path planned ahead')
            return                                                                      # one leg per cycle

    def process_planning(self):
        '''
        Description:    Timer function used to plan, publish and request, leg by leg.

        Args:
        Returns:
        '''

        # an exception that gets out would kill the node, so log it and try again next cycle
        try:
            self.run_sequence()
        except Exception as error:
            self.get_logger().error(f'Planning error: {error}')

    def run_sequence(self):
        '''
        Description:    One planning cycle of the run: PLAN a leg while standing still,
                        FOLLOW it until the eBot has finished, REQUEST the package after
                        leg 1, WAIT for it to land, then HANDOVER: stand beside the arm
                        until the package is off the deck, and drive home.

        Args:
        Returns:
        '''

        if self.grid is None or self.odom is None or self.state == 'DONE':
            return

        if self.state == 'PLAN':
            start, end = steps[self.step]

            # leg 1 starts at home, where the eBot has not moved yet, so it never waits on the
            # stillness check. Later legs start only once the eBot is really standing still.
            if self.step > 0 and not self.is_still():
                if self.speed_history:
                    mean_linear = sum(speed[0] for speed in self.speed_history) / len(self.speed_history)
                    mean_turn = sum(speed[1] for speed in self.speed_history) / len(self.speed_history)
                    self.get_logger().info(
                        f'Leg {self.step + 1}: waiting for the eBot to stand still '
                        f'(mean speed {mean_linear:.3f} m/s, mean turn {mean_turn:.3f} rad/s)',
                        throttle_duration_sec=2.0)
                return
            if self.now_s() - self.last_plan_try < plan_retry_s:
                return
            self.last_plan_try = self.now_s()

            # a path planned ahead is used as it is, otherwise it is planned now
            points = self.plans.get(self.step) or self.plan_path(start, end)
            if points is None:
                self.get_logger().error(f'Leg {self.step + 1}: no path found, will retry')
                return
            self.plans[self.step] = points

            self.publish_path(points, start, end)
            self.get_logger().info(f'Leg {self.step + 1}: path published')
            self.left_start = False
            self.still_since = None
            self.state = 'FOLLOW'

        elif self.state == 'FOLLOW':
            end = steps[self.step][1]
            if not self.step_finished(end):
                self.preplan()
                return

            self.get_logger().info(f'Leg {self.step + 1}: finished')
            if self.step == 0:
                self.state = 'REQUEST'
            elif self.step == 1:
                # standing beside the arm with the package on board: tell the arm
                self.ready_pub.publish(Bool(data=True))
                self.get_logger().info('eBot is beside the arm with the package, waiting for the arm to take it')
                self.state = 'HANDOVER'
            else:
                self.state = 'DONE'
                self.get_logger().info('Run complete, the eBot is home.')

        elif self.state == 'REQUEST':
            # the package is only requested while the eBot stands still on the ore drop pose
            if self.package_spawned:
                self.state = 'WAIT_PACKAGE'
            elif (not self.spawn_inflight and self.is_still()
                  and self.now_s() - self.last_spawn_try >= spawn_retry_s):
                self.request_ore_package()
            else:
                self.preplan()

        elif self.state == 'WAIT_PACKAGE':
            if self.now_s() - self.package_time >= package_settle_s:
                self.step += 1
                self.state = 'PLAN'
            else:
                self.preplan()

        elif self.state == 'HANDOVER':
            # the eBot stays put until the package is off its deck
            if self.package_removed:
                self.step += 1
                self.state = 'PLAN'
            else:
                self.preplan()


##################### FUNCTION DEFINITION #####################

def main():
    '''
    Description:    Main function which creates a ROS node and spins around for the
                    ebot_planner class to perform its task
    '''

    rclpy.init(args=sys.argv)                                           # initialisation

    ebot_planner_class = ebot_planner()                                 # creating a new object for class 'ebot_planner'
    ebot_planner_class.get_logger().info('Node created: eBot planner process')

    try:
        rclpy.spin(ebot_planner_class)                                  # spinning on the object to make it alive in ROS 2 DDS
    except KeyboardInterrupt:
        pass
    finally:
        ebot_planner_class.destroy_node()                               # destroy node after spin ends
        if rclpy.ok():
            rclpy.shutdown()                                            # shutdown process


if __name__ == '__main__':

    main()