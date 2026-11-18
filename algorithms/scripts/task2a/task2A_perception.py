#!/usr/bin/env python3


'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  This script should be used to implement Task 2A (perception) of StrataCobot (SC)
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
# Filename:         task2A_perception.py
# Functions:        detect_ores, main
# Nodes:            Publishing Topics  - [ /tf ]
#                   Subscribing Topics - [ /camera/camera/color/image_raw,
#                                          /camera/camera/aligned_depth_to_color/image_raw,
#                                          /camera/camera/color/camera_info, /tf, /tf_static ]


################### IMPORT MODULES #######################

import rclpy
import sys
import cv2
import math
import time
import tf2_ros
import numpy as np
from rclpy.node import Node
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import TransformStamped, PointStamped
from sensor_msgs.msg import CameraInfo, Image
from tf2_geometry_msgs import do_transform_point


##################### TASK CONSTANTS #######################

ore_types = ['azurite_ore', 'malachite_ore', 'vanadinite_ore']     # the three ore kinds
max_ores_per_type = 2                                               # at most two of each kind are on the conveyor, numbered from 1

color_topic = '/camera/camera/color/image_raw'
depth_topic = '/camera/camera/aligned_depth_to_color/image_raw'
camera_info_topic = '/camera/camera/color/camera_info'

base_frame = 'base_link'                    # parent frame of every ore transform

# HSV (lower, upper) bounds per ore kind, from Task 1A. H runs 0-179, S and V 0-255.
ore_hsv_bounds = {
    'azurite_ore':    (np.array([ 98, 150, 120]), np.array([112, 255, 255])),
    'malachite_ore':  (np.array([ 66, 150, 150]), np.array([ 82, 255, 255])),
    'vanadinite_ore': (np.array([  4, 190, 150]), np.array([ 16, 255, 255])),
}

min_contour_area = 150                      # pixels; smaller blobs are treated as noise
morph_kernel_size = 5                       # pixels; side of the square opening/closing kernel
depth_window_half = 4                       # pixels; the depth is the median of a (2 * this + 1) square

# Task 2A scores the centre of the ore's TOP FACE, which is what the camera measures, so nothing
# is subtracted from z. (Task 1A subtracted half the ore height to aim at the middle of the ore.)
ore_z_offset = 0.0

# An ore only counts while it is on the conveyor. Anything at a larger y in base_link is in a
# container already, and is not published, so a dropped ore is never mistaken for a new one.
conveyor_max_y = -0.20

match_distance_px = 60                      # a detection this close to a tracked ore is the same ore
smooth_reset_m = 0.03                       # a jump larger than this is a real move, not jitter
processing_period_s = 0.1                   # time between detection cycles
idle_exit_s = 45.0                          # wall-clock seconds with no ore left before the node exits


##################### CLASS DEFINITION #######################

class ore_tf(Node):
    '''
    ___CLASS___

    Description:    Detects the ores on the conveyor from the colour and depth cameras and
                    broadcasts a transform in base_link, named <ore_type>_<id>, for every ore
                    it can see. An ore the camera cannot see stops being published. The node
                    exits once the conveyor has been empty for idle_exit_s.
    '''

    def __init__(self):
        '''
        Description:    Initialization of class ore_tf
        '''

        super().__init__(
            'ore_tf_publisher',
            parameter_overrides=[rclpy.parameter.Parameter(
                'use_sim_time', rclpy.Parameter.Type.BOOL, True)])

        ############ Topic SUBSCRIPTIONS ############

        self.color_cam_sub = self.create_subscription(Image, color_topic, self.colorimagecb, 10)
        self.depth_cam_sub = self.create_subscription(Image, depth_topic, self.depthimagecb, 10)
        self.cam_info_sub = self.create_subscription(CameraInfo, camera_info_topic, self.caminfocb, 10)

        ############ Constructor VARIABLES/OBJECTS ############

        self.bridge = CvBridge()
        self.tf_buffer = tf2_ros.buffer.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self)
        self.timer = self.create_timer(processing_period_s, self.process_image)

        self.cv_image = None                    # colour raw image variable (from colorimagecb())
        self.depth_image = None                 # depth image in metres (from depthimagecb())
        self.color_frame_id = None              # optical frame of the colour camera
        self.fx = None                          # camera intrinsics (from caminfocb())
        self.fy = None
        self.cx = None
        self.cy = None

        self.tracked_ores = {ore_type: [] for ore_type in ore_types}    # {kind: [{'id': int, 'last_px': (x, y)}, ...]}
        self.smoothed_positions = {}            # {frame name: np.array([x, y, z])} last published position
        self.show_window = True                 # switched off when there is no display

        self.last_seen_wall = None              # wall-clock time an ore was last published
        self.idle_done = False                  # True once the conveyor has stayed empty for idle_exit_s

    ############ Callbacks ############

    def depthimagecb(self, data):
        '''
        Description:    Callback function for the aligned depth topic. Stores the frame as
                        float32 metres.

        Args:
            data        (Image):        Depth frame, 16UC1 in millimetres or 32FC1 in metres

        Returns:
        '''

        try:
            depth_image = self.bridge.imgmsg_to_cv2(data, desired_encoding='passthrough')
        except CvBridgeError as error:
            self.get_logger().error(f'Depth image conversion failed: {error}')
            return

        # 16UC1 is millimetres, 32FC1 is already metres
        if depth_image.dtype == np.uint16:
            depth_image = depth_image.astype(np.float32) / 1000.0
        else:
            depth_image = depth_image.astype(np.float32)

        self.depth_image = depth_image

    def colorimagecb(self, data):
        '''
        Description:    Callback function for the colour camera raw topic. Stores the frame
                        as BGR together with its optical frame id.

        Args:
            data        (Image):        Input coloured raw image frame

        Returns:
        '''

        try:
            self.cv_image = self.bridge.imgmsg_to_cv2(data, desired_encoding='bgr8')
            self.color_frame_id = data.header.frame_id
        except CvBridgeError as error:
            self.get_logger().error(f'Colour image conversion failed: {error}')

    def caminfocb(self, data):
        '''
        Description:    Callback function for the camera info topic. Stores the intrinsics
                        used to deproject a pixel.

        Args:
            data        (CameraInfo):   Calibration of the colour camera

        Returns:
        '''

        intrinsics = data.k
        self.fx = intrinsics[0]
        self.fy = intrinsics[4]
        self.cx = intrinsics[2]
        self.cy = intrinsics[5]

    ############ Helpers ############

    def assign_id(self, ore_type, pixel, claimed):
        '''
        Description:    Matches a detection to a tracked ore of the same kind by nearest
                        pixel distance, or starts tracking a new one (at most
                        max_ores_per_type). Ores in `claimed` were already matched this
                        frame, so two ores of one kind never share an id.

        Args:
            ore_type    (str):          Kind of the detected ore
            pixel       (tuple):        Pixel (cX, cY) of the detection
            claimed     (set):          Tracked indices already matched in this frame

        Returns:
            ore_id      (int or None):  1 or 2, or None when the detection is ignored
        '''

        tracked = self.tracked_ores[ore_type]

        # nearest unclaimed tracked ore inside the matching distance
        best_index = None
        best_distance = match_distance_px
        for index, entry in enumerate(tracked):
            if index in claimed:
                continue
            distance = math.hypot(pixel[0] - entry['last_px'][0], pixel[1] - entry['last_px'][1])
            if distance < best_distance:
                best_distance = distance
                best_index = index

        if best_index is not None:
            tracked[best_index]['last_px'] = pixel
            claimed.add(best_index)
            return tracked[best_index]['id']

        if len(tracked) >= max_ores_per_type:
            return None

        new_id = len(tracked) + 1
        tracked.append({'id': new_id, 'last_px': pixel})
        claimed.add(len(tracked) - 1)
        return new_id

    def depth_at(self, pixel):
        '''
        Description:    Depth at a pixel, taken as the median of a small window instead of
                        one noisy value.

        Args:
            pixel       (tuple):        Pixel (cX, cY) inside the image

        Returns:
            depth       (float or None):    Metres, None when the window has no valid depth
        '''

        height, width = self.depth_image.shape[:2]
        column, row = pixel

        patch = self.depth_image[max(0, row - depth_window_half):min(height, row + depth_window_half + 1),
                                 max(0, column - depth_window_half):min(width, column + depth_window_half + 1)]
        valid = patch[np.isfinite(patch) & (patch > 0.0)]
        if valid.size == 0:
            return None
        return float(np.median(valid))

    def pixel_to_base(self, pixel, depth, camera_to_base):
        '''
        Description:    Deprojects a pixel with its depth and expresses the point in base_link.

        Args:
            pixel       (tuple):        Pixel (cX, cY)
            depth       (float):        Depth at that pixel in metres
            camera_to_base  (TransformStamped):     Transform from the colour frame to base_link

        Returns:
            position    (np.ndarray):   (x, y, z) in base_link
        '''

        point_in_camera = PointStamped()
        point_in_camera.header.frame_id = self.color_frame_id
        point_in_camera.header.stamp = self.get_clock().now().to_msg()
        point_in_camera.point.x = (pixel[0] - self.cx) * depth / self.fx
        point_in_camera.point.y = (pixel[1] - self.cy) * depth / self.fy
        point_in_camera.point.z = depth

        point_in_base = do_transform_point(point_in_camera, camera_to_base).point
        return np.array([point_in_base.x, point_in_base.y, point_in_base.z - ore_z_offset])

    def smooth(self, name, position):
        '''
        Description:    Averages a new position with the last published one to cut jitter.
                        A jump larger than smooth_reset_m means the ore really moved, so
                        the new position is used as it is.

        Args:
            name        (str):          Ore frame name
            position    (np.ndarray):   Newly measured (x, y, z)

        Returns:
            position    (np.ndarray):   Position to publish
        '''

        previous = self.smoothed_positions.get(name)
        if previous is not None and np.linalg.norm(position - previous) < smooth_reset_m:
            position = 0.5 * previous + 0.5 * position
        self.smoothed_positions[name] = position
        return position

    def broadcast_ore(self, name, position):
        '''
        Description:    Publishes the transform of one ore in base_link.

        Args:
            name        (str):          Child frame name, <ore_type>_<id>
            position    (np.ndarray):   (x, y, z) of the top-face centre in base_link

        Returns:
        '''

        transform = TransformStamped()
        transform.header.stamp = self.get_clock().now().to_msg()
        transform.header.frame_id = base_frame
        transform.child_frame_id = name
        transform.transform.translation.x = float(position[0])
        transform.transform.translation.y = float(position[1])
        transform.transform.translation.z = float(position[2])
        transform.transform.rotation.w = 1.0
        self.tf_broadcaster.sendTransform(transform)

        self.last_seen_wall = time.monotonic()

    def conveyor_empty_for_too_long(self):
        '''
        Description:    True once ores have been seen and none has been published for
                        idle_exit_s, which means the task is over. The limit is long enough
                        to ride out the arm hiding the ores from the camera.

        Args:

        Returns:
            expired     (bool):         True when the node should shut down
        '''

        return (self.last_seen_wall is not None
                and time.monotonic() - self.last_seen_wall > idle_exit_s)

    ############ Main processing ############

    def process_image(self):
        '''
        Description:    Timer callback. Detects the ores in the latest frame, deprojects each
                        into base_link and broadcasts one transform per ore on the conveyor.

        Args:

        Returns:
        '''

        if (self.cv_image is None or self.depth_image is None
                or self.fx is None or self.color_frame_id is None):
            return

        try:
            camera_to_base = self.tf_buffer.lookup_transform(
                base_frame, self.color_frame_id, rclpy.time.Time())
        except (tf2_ros.LookupException, tf2_ros.ExtrapolationException,
                tf2_ros.ConnectivityException):
            return

        display_image = self.cv_image.copy()
        center_ore_list, ore_type_list = detect_ores(display_image)

        height, width = self.depth_image.shape[:2]
        claimed_this_frame = {ore_type: set() for ore_type in ore_types}

        for (cX, cY), ore_type in zip(center_ore_list, ore_type_list):
            if not (0 <= cX < width and 0 <= cY < height):
                continue

            depth = self.depth_at((cX, cY))
            if depth is None:
                continue

            position = self.pixel_to_base((cX, cY), depth, camera_to_base)

            # an ore in a container is not on the conveyor any more
            if position[1] > conveyor_max_y:
                continue

            ore_id = self.assign_id(ore_type, (cX, cY), claimed_this_frame[ore_type])
            if ore_id is None:
                continue

            name = f'{ore_type}_{ore_id}'
            self.broadcast_ore(name, self.smooth(name, position))

            cv2.putText(display_image, name, (cX - 20, cY - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        if self.show_window:
            try:
                cv2.imshow('Ore detections', display_image)
                cv2.waitKey(1)
            except cv2.error:
                self.show_window = False                # no display available


##################### FUNCTION DEFINITION #######################

def detect_ores(image):
    '''
    Description:    Finds the ores in a colour frame by colour and draws their outlines on it.

    Args:
        image       (numpy.ndarray):    BGR colour frame, outlined in place

    Returns:
        center_ore_list     (list):     Centre pixel (cX, cY) of every ore found
        ore_type_list       (list):     Kind of each ore, from ore_types, in the same order
    '''

    center_ore_list = []
    ore_type_list = []

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    kernel = np.ones((morph_kernel_size, morph_kernel_size), np.uint8)

    for ore_type in ore_types:
        lower, upper = ore_hsv_bounds[ore_type]

        # colour mask, with specks removed (opening) and small holes filled (closing)
        mask = cv2.inRange(hsv, lower, upper)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            if cv2.contourArea(contour) < min_contour_area:
                continue

            moments = cv2.moments(contour)
            if moments['m00'] == 0:
                continue

            cX = int(moments['m10'] / moments['m00'])
            cY = int(moments['m01'] / moments['m00'])

            center_ore_list.append((cX, cY))
            ore_type_list.append(ore_type)

            cv2.drawContours(image, [contour], -1, (0, 255, 0), 2)

    return center_ore_list, ore_type_list


def main():
    '''
    Description:    Main function which creates a ROS node and spins around for the
                    ore_tf class to perform its task, until the conveyor has been empty
                    for idle_exit_s
    '''

    rclpy.init(args=sys.argv)

    ore_tf_class = ore_tf()                     # creating a new object for class 'ore_tf'
    ore_tf_class.get_logger().info('Node created: Task 2A perception process')

    try:
        while rclpy.ok() and not ore_tf_class.idle_done:
            rclpy.spin_once(ore_tf_class, timeout_sec=0.1)
            if ore_tf_class.conveyor_empty_for_too_long():
                ore_tf_class.get_logger().info('no ores left on the conveyor, shutting down')
                ore_tf_class.idle_done = True
    except KeyboardInterrupt:
        pass
    finally:
        ore_tf_class.destroy_node()                 # destroy node after spin ends
        if rclpy.ok():
            rclpy.shutdown()                        # shutdown process


if __name__ == '__main__':

    main()