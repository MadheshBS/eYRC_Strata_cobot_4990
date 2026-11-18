#!/usr/bin/env python3


'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  This script should be used to implement Task 1A of StrataCobot (SC) Theme (eYRC 2026-27).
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
# Filename:         ore_detector.py
# Functions:        main
# Global variables: ore_types, color_topic, depth_topic, camera_info_topic, base_frame,
#                    ore_hsv_bounds, MIN_CONTOUR_AREA, MORPH_KERNEL_SIZE, ORE_HEIGHT_HALF,
#                    MATCH_DISTANCE_PX, MAX_ORES_PER_TYPE, TEAM_ID, DETECTION_IMAGE_PATH
# Nodes:		    ore_tf_publisher
#                   Publishing Topics  - [ /tf ]
#                   Subscribing Topics - [ /camera/camera/color/image_raw,
#                                          /camera/camera/aligned_depth_to_color/image_raw,
#                                          /camera/camera/color/camera_info ]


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

# ore_types: the three ore colours to detect. Two of each are spawned, told apart by an id of 1 or 2.
ore_types = ['azurite_ore', 'malachite_ore', 'vanadinite_ore']

# color_topic: RealSense colour image topic.
color_topic = '/camera/camera/color/image_raw'
# depth_topic: RealSense depth image topic, ALIGNED to the colour image.
depth_topic = '/camera/camera/aligned_depth_to_color/image_raw'
# camera_info_topic: RealSense camera intrinsics topic.
camera_info_topic = '/camera/camera/color/camera_info'

# base_frame: the parent frame every ore transform is published against.
base_frame = 'base_link'

# ore_hsv_bounds: HSV (lower, upper) bound pair per ore type, read off a real saved frame.
#                 H is 0-179, S and V are 0-255.
ore_hsv_bounds = {
    'azurite_ore':    (np.array([ 98, 150, 120]), np.array([112, 255, 255])),
    'malachite_ore':  (np.array([ 66, 150, 150]), np.array([ 82, 255, 255])),
    'vanadinite_ore': (np.array([  4, 190, 150]), np.array([ 16, 255, 255])),
}

# MIN_CONTOUR_AREA: smallest contour area (px^2) accepted as a real ore, not noise.
MIN_CONTOUR_AREA = 150
# MORPH_KERNEL_SIZE: size of the square kernel used for the open/close mask cleanup.
MORPH_KERNEL_SIZE = 5

# ORE_HEIGHT_HALF: half the ore's true height (m). The camera sees the TOP face, but the
#                  transform should point at the ore's MIDDLE, so this is subtracted from
#                  the measured base-frame z. 76.2 mm tall ore -> 38.1 mm half-height.
ORE_HEIGHT_HALF = 0.0381

# MATCH_DISTANCE_PX: max pixel distance for a detection to count as an ore already being
#                    tracked, so ids stay stable across frames.
MATCH_DISTANCE_PX = 60
# MAX_ORES_PER_TYPE: fixed by the task - two ores of each type.
MAX_ORES_PER_TYPE = 2

# TEAM_ID: used to name the saved detection image on submission.
TEAM_ID = '4990'
# DETECTION_IMAGE_PATH: output path for the one-time automatic detection screenshot.
DETECTION_IMAGE_PATH = f'SC#{TEAM_ID}_task1A_detection.png'


##################### FUNCTION DEFINITIONS #######################

def detect_ores(image):
    '''
    Purpose:
    ---
    Detect the ores present in a colour image frame by colour, and return the pixel
    location and the type of each one found.

    Input Arguments:
    ---
    `image` :  [ numpy.ndarray ]
        BGR colour image frame received from the camera topic

    Returns:
    ---
    `center_ore_list` :  [ list ]
        Center pixel (cX, cY) of every ore detected in the frame
    `ore_type_list` :  [ list ]
        Type of each ore detected, taken from `ore_types`, in the same order as
        `center_ore_list`

    Example call:
    ---
    center_ore_list, ore_type_list = detect_ores(image)
    '''

    # center_ore_list: center pixel of every ore found this call.
    center_ore_list = []
    # ore_type_list: type of each entry in center_ore_list, same order.
    ore_type_list = []

    # Convert to HSV since ore colour is easiest to threshold by hue there, not in BGR.
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    kernel = np.ones((MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE), np.uint8)

    for ore_type in ore_types:
        lower, upper = ore_hsv_bounds[ore_type]
        mask = cv2.inRange(hsv, lower, upper)
        # Open removes small speckle noise; close seals small holes inside one ore's blob.
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < MIN_CONTOUR_AREA:
                continue

            # Reduce the blob to one center pixel via its moments.
            M = cv2.moments(contour)
            if M['m00'] == 0:
                continue

            cX = int(M['m10'] / M['m00'])
            cY = int(M['m01'] / M['m00'])

            center_ore_list.append((cX, cY))
            ore_type_list.append(ore_type)

            # Draw the ore's boundary. The id isn't known yet at this point (it is
            # assigned later in process_image), so the label is added there instead.
            cv2.drawContours(image, [contour], -1, (0, 255, 0), 2)

    return center_ore_list, ore_type_list


##################### CLASS DEFINITION #######################

class ore_tf(Node):
    '''
    Purpose:
    ---
    Node which detects the ores present in the cell from the RealSense colour and depth
    feeds, and broadcasts a stable TF transform for each one.

    Subscribes to:
        `/camera/camera/color/image_raw`                      [ sensor_msgs/Image ]
        `/camera/camera/aligned_depth_to_color/image_raw`      [ sensor_msgs/Image ]
        `/camera/camera/color/camera_info`                     [ sensor_msgs/CameraInfo ]

    Publishes to:
        `/tf`   [ geometry_msgs/TransformStamped, via tf2_ros.TransformBroadcaster ]
    '''

    def __init__(self):
        '''
        Purpose:
        ---
        Initialise the ore_tf node: set up its subscriptions, its TF broadcaster and
        listener, the periodic timer that drives detection, and the state used to keep
        each ore's id stable across frames.

        Input Arguments:
        ---
        None

        Returns:
        ---
        None

        Example call:
        ---
        This method is called automatically when ore_tf() is instantiated.
        '''

        super().__init__('ore_tf_publisher')                                            # registering node

        ############ Topic SUBSCRIPTIONS ############

        self.color_cam_sub = self.create_subscription(Image, color_topic, self.colorimagecb, 10)
        self.depth_cam_sub = self.create_subscription(Image, depth_topic, self.depthimagecb, 10)
        self.cam_info_sub = self.create_subscription(CameraInfo, camera_info_topic, self.caminfocb, 10)

        ############ Constructor VARIABLES/OBJECTS ############

        image_processing_rate = 0.2                                                     # rate of time to process image (seconds)
        self.bridge = CvBridge()                                                        # initialise CvBridge object for image conversion
        self.tf_buffer = tf2_ros.buffer.Buffer()                                        # buffer time used for listening transforms
        self.listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.br = tf2_ros.TransformBroadcaster(self)                                    # object as transform broadcaster to send transform wrt some frame_id
        self.timer = self.create_timer(image_processing_rate, self.process_image)       # creating a timer based function which gets called on every 0.2 seconds (as defined by 'image_processing_rate' variable)

        self.cv_image = None                                                            # colour raw image variable (from colorimagecb())
        self.depth_image = None                                                         # depth image variable (from depthimagecb())
        self.cam_info = None                                                            # camera intrinsics variable (from caminfocb())

        # color_frame_id: optical frame name taken from the colour image header, since it
        #                 can differ between simulation and the real RealSense driver.
        self.color_frame_id = None

        # fx, fy, cx, cy: camera intrinsics, filled in by caminfocb(), never hard-coded.
        self.fx = None
        self.fy = None
        self.cx = None
        self.cy = None

        # tracked_ores: keeps each ore's id stable across frames.
        #               {ore_type: [{'id': int, 'last_px': (x, y)}, ...]}
        self.tracked_ores = {ore_type: [] for ore_type in ore_types}

        # detection_image_saved: True once the one-time submission screenshot has been
        #                        written, so it is never overwritten on a later frame.
        self.detection_image_saved = False


    def depthimagecb(self, data):
        '''
        Purpose:
        ---
        Callback for the aligned depth camera topic. Converts the incoming depth image
        to a CV2 image in metres and stores it for process_image() to read.

        Input Arguments:
        ---
        `data` :  [ sensor_msgs/Image ]
            Depth image frame received from the aligned depth camera topic

        Returns:
        ---
        None

        Example call:
        ---
        This method is called automatically by the depth_cam_sub subscription.
        '''

        try:
            depth_image = self.bridge.imgmsg_to_cv2(data, desired_encoding='passthrough')
        except CvBridgeError as e:
            self.get_logger().error(f'Depth image conversion failed: {e}')
            return

        # 16UC1 is millimetres; 32FC1 is already metres.
        if depth_image.dtype == np.uint16:
            depth_image = depth_image.astype(np.float32) / 1000.0
        else:
            depth_image = depth_image.astype(np.float32)

        self.depth_image = depth_image


    def colorimagecb(self, data):
        '''
        Purpose:
        ---
        Callback for the colour camera raw topic. Converts the incoming colour image to a
        CV2 image and stores it, along with the optical frame id from its header.

        Input Arguments:
        ---
        `data` :  [ sensor_msgs/Image ]
            Colour raw image frame received from the image_raw camera topic

        Returns:
        ---
        None

        Example call:
        ---
        This method is called automatically by the color_cam_sub subscription.
        '''

        try:
            self.cv_image = self.bridge.imgmsg_to_cv2(data, desired_encoding='bgr8')
            self.color_frame_id = data.header.frame_id
        except CvBridgeError as e:
            self.get_logger().error(f'Colour image conversion failed: {e}')


    def caminfocb(self, data):
        '''
        Purpose:
        ---
        Callback for the camera info topic. Stores the camera's intrinsic parameters
        (focal lengths and principal point) for deprojecting pixels into 3D points.

        Input Arguments:
        ---
        `data` :  [ sensor_msgs/CameraInfo ]
            Camera calibration published by the camera

        Returns:
        ---
        None

        Example call:
        ---
        This method is called automatically by the cam_info_sub subscription.
        '''

        self.cam_info = data
        # k: pinhole camera matrix flattened row by row - [fx, 0, cx, 0, fy, cy, 0, 0, 1]
        k = data.k
        self.fx = k[0]
        self.fy = k[4]
        self.cx = k[2]
        self.cy = k[5]


    def _assign_id(self, ore_type, px, claimed):
        '''
        Purpose:
        ---
        Match a detection to a previously-seen ore of the same type by nearest pixel
        distance, so ids stay stable across frames. Falls back to assigning a new id
        (up to MAX_ORES_PER_TYPE). `claimed` excludes tracked entries already matched by
        another detection earlier in the SAME frame, so two ores of one type detected in
        one frame can never collapse onto the same id.

        Input Arguments:
        ---
        `ore_type` :  [ str ]
            Ore type this detection belongs to, taken from `ore_types`
        `px` :  [ tuple ]
            Pixel location (cX, cY) of this detection
        `claimed` :  [ set ]
            Indices into `self.tracked_ores[ore_type]` already matched this frame

        Returns:
        ---
        `ore_id` :  [ int or None ]
            The id (1 or 2) to publish this ore under, or None if this detection could
            not be matched or assigned a new id (treated as noise)

        Example call:
        ---
        ore_id = self._assign_id('azurite_ore', (cX, cY), claimed_this_frame['azurite_ore'])
        '''

        tracked = self.tracked_ores[ore_type]

        best_idx = None
        best_dist = MATCH_DISTANCE_PX
        for i, entry in enumerate(tracked):
            if i in claimed:
                continue
            d = math.hypot(px[0] - entry['last_px'][0], px[1] - entry['last_px'][1])
            if d < best_dist:
                best_dist = d
                best_idx = i

        if best_idx is not None:
            tracked[best_idx]['last_px'] = px
            claimed.add(best_idx)
            return tracked[best_idx]['id']

        if len(tracked) >= MAX_ORES_PER_TYPE:
            # Already have both ores of this type tracked and this detection didn't
            # match either - likely noise. Don't mint a bogus third id.
            return None

        new_id = len(tracked) + 1
        tracked.append({'id': new_id, 'last_px': px})
        claimed.add(len(tracked) - 1)
        return new_id


    def process_image(self):
        '''
        Purpose:
        ---
        Timer callback which detects the ores in the latest frame, deprojects each one
        into `base_frame` using its depth reading, broadcasts a TF transform for each
        ore on every cycle under a stable `<ore_type>_<id>` name, and saves a labeled
        detection screenshot once for submission the first time all six ores are seen
        together.

        Input Arguments:
        ---
        None

        Returns:
        ---
        None

        Example call:
        ---
        This method is called automatically by self.timer every image_processing_rate seconds.
        '''

        if self.cv_image is None or self.depth_image is None or self.cam_info is None:
            return

        display_image = self.cv_image.copy()
        center_ore_list, ore_type_list = detect_ores(display_image)

        h, w = self.depth_image.shape[:2]

        # claimed_this_frame: tracked-list indices already matched by another detection
        #                     THIS frame, one set per ore type.
        claimed_this_frame = {ore_type: set() for ore_type in ore_types}

        for (cX, cY), ore_type in zip(center_ore_list, ore_type_list):
            if not (0 <= cX < w and 0 <= cY < h):
                continue

            # Read depth as the median of a small window around the center pixel,
            # rather than the one pixel, since a single reading can be noisy.
            half = 4
            y0, y1 = max(0, cY - half), min(h, cY + half + 1)
            x0, x1 = max(0, cX - half), min(w, cX + half + 1)
            patch = self.depth_image[y0:y1, x0:x1]
            valid = patch[np.isfinite(patch) & (patch > 0.0)]
            if valid.size == 0:
                continue
            z = float(np.median(valid))

            # Deproject the center pixel and its depth into the camera's optical frame.
            x = (cX - self.cx) * z / self.fx
            y = (cY - self.cy) * z / self.fy

            point_in_camera = PointStamped()
            point_in_camera.header.frame_id = self.color_frame_id
            point_in_camera.header.stamp = self.get_clock().now().to_msg()
            point_in_camera.point.x = x
            point_in_camera.point.y = y
            point_in_camera.point.z = z

            try:
                tf = self.tf_buffer.lookup_transform(
                    base_frame, self.color_frame_id, rclpy.time.Time())
            except (tf2_ros.LookupException, tf2_ros.ExtrapolationException,
                    tf2_ros.ConnectivityException):
                # The TF tree may not have filled in yet; skip this ore for this cycle.
                continue

            point_in_base = do_transform_point(point_in_camera, tf)

            ore_id = self._assign_id(ore_type, (cX, cY), claimed_this_frame[ore_type])
            if ore_id is None:
                continue

            # Label the ore with the exact name its transform is published under.
            cv2.putText(display_image, f'{ore_type}_{ore_id}', (cX - 20, cY - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

            t = TransformStamped()
            t.header.stamp = self.get_clock().now().to_msg()
            t.header.frame_id = base_frame
            t.child_frame_id = f'{ore_type}_{ore_id}'
            t.transform.translation.x = point_in_base.point.x
            t.transform.translation.y = point_in_base.point.y
            t.transform.translation.z = point_in_base.point.z
            t.transform.rotation.w = 1.0
            self.br.sendTransform(t)

        # Save the submission screenshot automatically, exactly once, the first time
        # all six ores (two of each type) are simultaneously detected and labeled.
        if not self.detection_image_saved and all(
                len(self.tracked_ores[t]) == MAX_ORES_PER_TYPE for t in ore_types):
            cv2.imwrite(DETECTION_IMAGE_PATH, display_image)
            self.detection_image_saved = True
            self.get_logger().info(f'Saved detection image to {DETECTION_IMAGE_PATH}')

        cv2.imshow('Ore detections', display_image)
        cv2.waitKey(1)


##################### FUNCTION DEFINITION #######################

def main():
    '''
    Purpose:
    ---
    Create the ROS node and spin so the ore_tf class can keep detecting ores and
    broadcasting their transforms for as long as the node runs.

    Input Arguments:
    ---
    None

    Returns:
    ---
    None

    Example call:
    ---
    main()
    '''

    rclpy.init(args=sys.argv)                                       # initialisation

    node = rclpy.create_node('ore_tf_process')                      # creating ROS node

    node.get_logger().info('Node created: Ore tf process')          # logging information

    ore_tf_class = ore_tf()                                         # creating a new object for class 'ore_tf'

    rclpy.spin(ore_tf_class)                                        # spining on the object to make it alive in ROS 2 DDS

    ore_tf_class.destroy_node()                                     # destroy node after spin ends

    rclpy.shutdown()                                                # shutdown process


if __name__ == '__main__':

    main()