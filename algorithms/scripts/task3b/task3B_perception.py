#!/usr/bin/env python3


'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  This script should be used to implement Task 3A (perception) of StrataCobot (SC)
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
# Filename:         task3A_perception.py
# Functions:
#                   detect_ores, transform_to_matrix, main
# Nodes:            Publishing Topics  - [ /tf ]
#                   Subscribing Topics - [ /camera/camera/color/image_raw,
#                                          /camera/camera/aligned_depth_to_color/image_raw,
#                                          /camera/camera/color/camera_info, /tf, /tf_static ]


################### IMPORT MODULES #######################

import rclpy
import sys
import cv2
import math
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

base_frame = 'base_link'                    # parent frame of every transform published here

# HSV (lower, upper) bounds per ore kind, from Task 1A. H runs 0-179, S and V 0-255.
ore_hsv_bounds = {
    'azurite_ore':    (np.array([ 98, 150, 120]), np.array([112, 255, 255])),
    'malachite_ore':  (np.array([ 66, 150, 150]), np.array([ 82, 255, 255])),
    'vanadinite_ore': (np.array([  4, 190, 150]), np.array([ 16, 255, 255])),
}

min_contour_area = 150                      # pixels; smaller blobs are treated as noise
morph_kernel_size = 5                       # pixels; side of the square opening/closing kernel
depth_window_half = 4                       # pixels; the depth is the median of a (2 * this + 1) square

# The score is on the centre of the item's TOP FACE, which is what the camera measures, so nothing
# is subtracted from z.
ore_z_offset = 0.0

# An ore only counts while it is on the conveyor. Anything at a larger y in base_link is in a
# container already, and is not published, so a dropped ore is never mistaken for a new one.
conveyor_max_y = -0.20

# conveyor_x / conveyor_z: the box in base_link the ores can lie in. An orange blob on the floor at
# (1.84, -1.14, -0.26) was once published as an ore, which the arm then tried to pick. Real ores
# have been seen at x -0.49..0.10, y -0.81..-0.63, z -0.065, so the box is wide round them.
conveyor_x = (-0.90, 0.50)
conveyor_z = (-0.15, 0.05)

match_distance_px = 60                      # a detection this close to a tracked ore is the same ore
smooth_reset_m = 0.03                       # a jump larger than this is a real move, not jitter
smooth_previous_weight = 0.5                # share of the last published position kept when smoothing
processing_period_s = 0.1                   # time between detection cycles

############ The ore package ############

package_name = 'ore_package'                # child frame of the package transform

# package_hsv_bounds: HSV bounds for the magenta top marker of the ore package
package_hsv_bounds = (np.array([135, 70, 50]), np.array([170, 255, 255]))

# package_roi_x / package_roi_y: where the package can be, in base_link, while on the eBot beside the arm
package_roi_x = (0.15, 1.30)                # metres, base_link x
package_roi_y = (-0.70, 0.70)               # metres, base_link y

package_min_area_px = 60                    # pixels; kept low so the package is found at 2.5 m camera distance
package_top_band_m = 0.020                  # points within this of the highest ones make up the top face
package_top_percentile = 90                 # percentile of z taken as height of top face
package_min_points = 30                     # minimum valid depth points in the whole blob
package_min_top_points = 10                 # minimum points left in the top-face band


##################### CLASS DEFINITION #######################

class ore_tf(Node):
    '''
    ___CLASS___

    Description:    Detects the ores on the conveyor and the ore package on the eBot from the
                    colour and depth cameras, and broadcasts a transform in base_link for every
                    item it can see: <ore_type>_<id> for an ore, ore_package for the package.
                    An item the camera cannot see stops being published. The node keeps running
                    for the whole run, because the package arrives long after the ores.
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
        self.fx = None                          # focal length in x, pixels (from caminfocb())
        self.fy = None                          # focal length in y, pixels (from caminfocb())
        self.cx = None                          # principal point x, pixels (from caminfocb())
        self.cy = None                          # principal point y, pixels (from caminfocb())

        self.tracked_ores = {ore_type: [] for ore_type in ore_types}    # {kind: [{'id': int, 'last_px': (x, y)}, ...]}
        self.smoothed_positions = {}            # {frame name: np.array([x, y, z])} last published position
        self.show_window = True                 # switched off when there is no display

        self.package_seen = False               # True once the package has been published at least once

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
            pixel           (tuple):                Pixel (cX, cY)
            depth           (float):                Depth at that pixel in metres
            camera_to_base  (TransformStamped):     Transform from the colour frame to base_link

        Returns:
            position        (np.ndarray):           (x, y, z) in base_link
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
                        A jump larger than smooth_reset_m means the item really moved, so
                        the new position is used as it is.

        Args:
            name        (str):          Frame name
            position    (np.ndarray):   Newly measured (x, y, z)

        Returns:
            position    (np.ndarray):   Position to publish
        '''

        previous = self.smoothed_positions.get(name)
        if previous is not None and np.linalg.norm(position - previous) < smooth_reset_m:
            position = (smooth_previous_weight * previous
                        + (1.0 - smooth_previous_weight) * position)
        self.smoothed_positions[name] = position
        return position

    def broadcast_item(self, name, position):
        '''
        Description:    Publishes the transform of one item in base_link.

        Args:
            name        (str):          Child frame name, <ore_type>_<id> or ore_package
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

    def find_package(self, camera_to_base):
        '''
        Description:    Finds the ore package by colour and returns the centre of its top face
                        in base_link. The camera also sees the package's side, so the blob is
                        deprojected pixel by pixel and only the points at the top height are
                        averaged. That gives the top face, not the middle of the whole blob.

        Args:
            camera_to_base  (TransformStamped):     Transform from the colour frame to base_link

        Returns:
            result          (tuple or None):        (position, contour) with position an (x, y, z)
                                                    array, or None when the package is not in view
        '''

        hsv = cv2.cvtColor(self.cv_image, cv2.COLOR_BGR2HSV)
        lower, upper = package_hsv_bounds
        kernel = np.ones((morph_kernel_size, morph_kernel_size), np.uint8)

        # colour mask, with specks removed (opening) and small holes filled (closing)
        mask = cv2.inRange(hsv, lower, upper)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = [contour for contour in contours if cv2.contourArea(contour) >= package_min_area_px]
        if not contours:
            return None
        contour = max(contours, key=cv2.contourArea)

        # every pixel of the blob, with its depth
        blob = np.zeros(mask.shape, np.uint8)
        cv2.drawContours(blob, [contour], -1, 255, -1)
        rows, columns = np.nonzero(blob)
        depths = self.depth_image[rows, columns]
        valid = np.isfinite(depths) & (depths > 0.0)
        if valid.sum() < package_min_points:
            return None
        rows, columns, depths = rows[valid], columns[valid], depths[valid]

        # deproject all of them into the colour frame, then into base_link
        camera_points = np.vstack(((columns - self.cx) * depths / self.fx,
                                   (rows - self.cy) * depths / self.fy,
                                   depths))
        rotation, translation = transform_to_matrix(camera_to_base)
        base_points = rotation @ camera_points + translation[:, None]

        # the top face is the highest part of the blob
        top_height = np.percentile(base_points[2], package_top_percentile)
        top_points = base_points[:, base_points[2] >= top_height - package_top_band_m]
        if top_points.shape[1] < package_min_top_points:
            return None
        position = top_points.mean(axis=1)

        # a blob that is not where the package can be is not the package
        if not (package_roi_x[0] <= position[0] <= package_roi_x[1]
                and package_roi_y[0] <= position[1] <= package_roi_y[1]):
            return None

        position[2] -= ore_z_offset
        return position, contour

    ############ Main processing ############

    def process_image(self):
        '''
        Description:    Timer callback. Detects the ores and the package in the latest frame,
                        deprojects each into base_link and broadcasts one transform per item.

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

        for (center_x, center_y), ore_type in zip(center_ore_list, ore_type_list):
            if not (0 <= center_x < width and 0 <= center_y < height):
                continue

            depth = self.depth_at((center_x, center_y))
            if depth is None:
                continue
            position = self.pixel_to_base((center_x, center_y), depth, camera_to_base)

            # an ore in a container, or something else of the same colour, is not on the conveyor
            if not (conveyor_x[0] <= position[0] <= conveyor_x[1]
                    and position[1] <= conveyor_max_y
                    and conveyor_z[0] <= position[2] <= conveyor_z[1]):
                continue

            ore_id = self.assign_id(ore_type, (center_x, center_y), claimed_this_frame[ore_type])
            if ore_id is None:
                continue

            name = f'{ore_type}_{ore_id}'
            self.broadcast_item(name, self.smooth(name, position))

            cv2.putText(display_image, name, (center_x - 20, center_y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        # the package, while it rides on the eBot beside the arm
        found = self.find_package(camera_to_base)
        if found is not None:
            position, contour = found
            self.broadcast_item(package_name, self.smooth(package_name, position))
            if not self.package_seen:
                self.package_seen = True
                self.get_logger().info(
                    f'ore_package found at ({position[0]:.3f}, {position[1]:.3f}, {position[2]:.3f}) in base_link')

            cv2.drawContours(display_image, [contour], -1, (0, 255, 255), 2)
            moments = cv2.moments(contour)
            if moments['m00'] != 0:
                cv2.putText(display_image, package_name,
                            (int(moments['m10'] / moments['m00']) - 30, int(moments['m01'] / moments['m00'])),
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
        image               (numpy.ndarray):    BGR colour frame, outlined in place

    Returns:
        center_ore_list     (list):             Centre pixel (center_x, center_y) of every ore found
        ore_type_list       (list):             Kind of each ore, from ore_types, in the same order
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

            center_x = int(moments['m10'] / moments['m00'])
            center_y = int(moments['m01'] / moments['m00'])

            center_ore_list.append((center_x, center_y))
            ore_type_list.append(ore_type)

            cv2.drawContours(image, [contour], -1, (0, 255, 0), 2)

    return center_ore_list, ore_type_list


def transform_to_matrix(transform):
    '''
    Description:    Turns a TransformStamped into a rotation matrix and a translation vector,
                    so a whole array of points can be moved between frames in one step.

    Args:
        transform   (TransformStamped):     Transform from a child frame to its parent

    Returns:
        rotation    (np.ndarray):           3 x 3 rotation matrix
        translation (np.ndarray):           Translation vector of length 3
    '''

    quaternion = transform.transform.rotation
    offset = transform.transform.translation
    qx, qy, qz, qw = quaternion.x, quaternion.y, quaternion.z, quaternion.w

    rotation = np.array([
        [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw),       2.0 * (qx * qz + qy * qw)],
        [2.0 * (qx * qy + qz * qw),       1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
        [2.0 * (qx * qz - qy * qw),       2.0 * (qy * qz + qx * qw),       1.0 - 2.0 * (qx * qx + qy * qy)],
    ])
    return rotation, np.array([offset.x, offset.y, offset.z])


def main():
    '''
    Description:    Main function which creates a ROS node and spins around for the
                    ore_tf class to perform its task
    '''

    rclpy.init(args=sys.argv)

    ore_tf_class = ore_tf()                     # creating a new object for class 'ore_tf'
    ore_tf_class.get_logger().info('Node created: Task 3A perception process')

    try:
        rclpy.spin(ore_tf_class)                # spinning on the object to make it alive in ROS 2 DDS
    except KeyboardInterrupt:
        pass
    finally:
        ore_tf_class.destroy_node()             # destroy node after spin ends
        if rclpy.ok():
            rclpy.shutdown()                    # shutdown process


if __name__ == '__main__':

    main()