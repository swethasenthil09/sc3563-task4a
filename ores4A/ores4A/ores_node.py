#!/usr/bin/env python3
# -*- coding: utf-8 -*-

'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  This script implements Task 2A Perception for the StrataCobot (SC) Theme.
*
*  Purpose:
*    Detect ores on the conveyor belt (azurite, malachite, vanadinite) using the
*    mast-mounted RealSense camera, compute the 3D top-center coordinates of each
*    detected ore in the 'base_link' frame, and continuously broadcast TF transforms
*    on /tf while each ore remains visible on the conveyor.
*
*  Ores in Task 2A:
*    - Azurite (blue): 2 ores -> frames 'azurite_ore_1', 'azurite_ore_2'
*    - Malachite (green): 1 ore -> frame 'malachite_ore_1'
*    - Vanadinite (orange): 1 ore -> frame 'vanadinite_ore_1'
*
*  Topics Subscribed:
*    - /camera/camera/color/image_raw (sensor_msgs/msg/Image)
*    - /camera/camera/aligned_depth_to_color/image_raw (sensor_msgs/msg/Image, 32FC1 in metres)
*    - /camera/camera/color/camera_info (sensor_msgs/msg/CameraInfo)
*
*  Transforms Broadcasted:
*    - Parent frame: 'base_link'
*    - Child frames: 'azurite_ore_1', 'azurite_ore_2', 'malachite_ore_1', 'vanadinite_ore_1'
*    - Target accuracy: Within 0.05 m straight-line 3D error from ore top-center.
*
*****************************************************************************************
'''

# Team ID:          3563
# Author List:      e-Yantra Team SC#3563
# Filename:         task2A_perception.py
# Functions:        detect_ores, main
# Nodes:            task2a_perception (Publishes /tf, subscribes camera topics)

import math
import os
import sys
# pyrefly: ignore [missing-import]
import cv2
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSHistoryPolicy, QoSReliabilityPolicy, QoSDurabilityPolicy
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import PointStamped, TransformStamped
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Bool, Int32
import tf2_ros
from tf2_ros import TransformException
from tf2_geometry_msgs import do_transform_point

##################### TASK CONSTANTS #######################

# The parent frame every ore transform is published against.
BASE_FRAME = 'base_link'

# The camera optical frame where 3D back-projected coordinates are defined.
CAMERA_OPTICAL_FRAME = 'camera_color_optical_frame'

# Ore types present in the simulation.
# Task 2A features 4 ores in total: 2 azurite, 1 malachite, 1 vanadinite.
ORE_TYPES = ['azurite_ore', 'malachite_ore', 'vanadinite_ore']

# RealSense camera topics (depth is aligned to color).
COLOR_TOPIC = '/camera/camera/color/image_raw'
DEPTH_TOPIC = '/camera/camera/aligned_depth_to_color/image_raw'
CAMERA_INFO_TOPIC = '/camera/camera/color/camera_info'

# Image processing and TF publication rate in seconds (10 Hz).
IMAGE_PROCESSING_RATE = 0.1

# HSV colour ranges calibrated for the ore top faces in Gazebo Kepler world (Task 4B).
# Ranges are strictly disjoint in Hue to avoid cross-classification:
#   - Vanadinite (red/orange): Hue 3 - 16, Sat 200 - 255, Val 140 - 255 (rejects Mars ground Sat ~153)
#   - Malachite (green):       Hue 38 - 88 (captures both H~72 and H~76 ores; rejects yellow rails H~30)
#   - Azurite (blue):          Hue 90 - 135 (captures H~106 ores without overlapping malachite)
COLOUR_RANGES = {
    'vanadinite_ore': (
        np.array([3, 215, 180], dtype=np.uint8),
        np.array([16, 255, 255], dtype=np.uint8)
    ),
    'malachite_ore': (
        np.array([38, 50, 50], dtype=np.uint8),
        np.array([88, 255, 255], dtype=np.uint8)
    ),
    'azurite_ore': (
        np.array([90, 50, 40], dtype=np.uint8),
        np.array([135, 255, 255], dtype=np.uint8)
    )
}

# Maximum expected counts per ore type in Task 2A
MAX_EXPECTED_ORES = {
    'azurite_ore': 2,
    'malachite_ore': 2,
    'vanadinite_ore': 2
}

# Contour area bounds to isolate ore top faces and reject noise or terrain.
MIN_CONTOUR_AREA = 100
MAX_CONTOUR_AREA = 2500
MAX_PLAUSIBLE_ORE_AREA = 1500

# Maximum pixel distance to associate a detection with an existing tracked ore across frames.
MAX_MATCH_DISTANCE_PIXELS = 45.0


##################### FUNCTION DEFINITIONS #######################

def detect_ores(image):
    '''
    Detect ore top faces by colour segmentation in HSV space.
    Extracts valid contours for each ore type based on calibrated HSV thresholds
    and area constraints. Retains contour area and local HSV statistics as metadata.
    Detections from different colours are not discarded based on centroid distance;
    any spatial ambiguity is flagged for diagnostic reporting.

    Args:
        image (numpy.ndarray): BGR image frame from color camera topic.

    Returns:
        center_ore_list (list): List of (cX, cY) pixel coordinates for detected ore centroids.
        ore_type_list (list): List of corresponding ore type strings.
        diag_info (dict): Diagnostic info per ore type with candidate metadata, valid counts, and ambiguities.
    '''
    # Convert the input image from BGR to HSV colourspace.
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    height, width = hsv.shape[:2]

    # 3x3 morphological kernel to filter isolated noise and close tiny contours.
    kernel = np.ones((3, 3), np.uint8)

    diag_info = {'ambiguities': []}
    accepted_detections = []

    for ore_type, (lower, upper) in COLOUR_RANGES.items():
        # Generate binary mask for current ore colour range.
        raw_mask = cv2.inRange(hsv, lower, upper)
        raw_mask_nonzero = int(cv2.countNonZero(raw_mask))

        # Morphological closing fills small gaps and preserves ore face continuity.
        mask = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, kernel)

        # Morphological opening removes small specks.
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        # Extract external contours.
        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        all_raw_contours = []
        ore_cands = []
        for contour in contours:
            area = float(cv2.contourArea(contour))

            # Compute image moments for centroid calculation before any filtering
            M = cv2.moments(contour)
            if M['m00'] != 0:
                cX = int(M['m10'] / M['m00'])
                cY = int(M['m01'] / M['m00'])
            else:
                cX, cY = 0, 0

            # Conveyor region constraint: ores on conveyor belt lie at cX >= 380 and cY >= 190.
            # Reject contours in the rover/hopper (cX < 380) and arena rocks above the belt (cY < 190).
            is_conveyor = (cX >= 380 and cY >= 190)
            is_accepted = (MIN_CONTOUR_AREA <= area <= MAX_CONTOUR_AREA and M['m00'] != 0 and is_conveyor)
            all_raw_contours.append({
                'centroid': (cX, cY),
                'area': area,
                'accepted': is_accepted
            })

            # Filter out contours outside the expected ore top-face size or off-conveyor.
            if not is_accepted:
                continue

            # Sample 5x5 patch around centroid to gather HSV statistics for threshold evidence
            patch = hsv[max(0, cY - 2):min(height, cY + 3), max(0, cX - 2):min(width, cX + 3)]
            if patch.size > 0:
                mean_h = float(np.mean(patch[:, :, 0]))
                mean_s = float(np.mean(patch[:, :, 1]))
                mean_v = float(np.mean(patch[:, :, 2]))
            else:
                mean_h, mean_s, mean_v = 0.0, 0.0, 0.0

            cand = {
                'centroid': (cX, cY),
                'ore_type': ore_type,
                'area': area,
                'hsv': (mean_h, mean_s, mean_v)
            }
            ore_cands.append(cand)
            accepted_detections.append(cand)

        diag_info[ore_type] = {
            'candidates': ore_cands,
            'raw_mask': raw_mask,
            'raw_mask_nonzero': raw_mask_nonzero,
            'all_raw_contours': all_raw_contours,
            'raw_count': len(ore_cands),
            'raw_centroids': [c['centroid'] for c in ore_cands],
            'accepted_count': len(ore_cands),
            'accepted_centroids': [c['centroid'] for c in ore_cands]
        }

    # Inspect for cross-colour ambiguities (e.g. two different colours detecting centroids within 20px).
    # Per requirement 7, do not discard detections based on distance alone; record ambiguities for logging.
    for i in range(len(accepted_detections)):
        for j in range(i + 1, len(accepted_detections)):
            d1 = accepted_detections[i]
            d2 = accepted_detections[j]
            if d1['ore_type'] != d2['ore_type']:
                dist = math.hypot(d1['centroid'][0] - d2['centroid'][0], d1['centroid'][1] - d2['centroid'][1])
                if dist < 20.0:
                    diag_info['ambiguities'].append(
                        (d1['ore_type'], d1['centroid'], d2['ore_type'], d2['centroid'], dist)
                    )

    center_ore_list = [d['centroid'] for d in accepted_detections]
    ore_type_list = [d['ore_type'] for d in accepted_detections]

    return center_ore_list, ore_type_list, diag_info


##################### CLASS DEFINITION #######################

class Task4BPerception(Node):
    '''
    ROS 2 Node for Task 4B Perception.
    Detects ores, computes 3D coordinates of top-center, filters sensor noise,
    and broadcasts TF transforms relative to base_link continuously.
    '''

    def __init__(self):
        super().__init__(
            'task4b_perception',
            parameter_overrides=[rclpy.parameter.Parameter(
                'use_sim_time', rclpy.Parameter.Type.BOOL, False)])
        self.get_logger().info('Task 4B Perception node initializing...')

        ############ TOPIC SUBSCRIPTIONS ############
        self.color_cam_sub = self.create_subscription(
            Image, COLOR_TOPIC, self.colorimagecb, 10
        )
        self.depth_cam_sub = self.create_subscription(
            Image, DEPTH_TOPIC, self.depthimagecb, 10
        )
        self.cam_info_sub = self.create_subscription(
            CameraInfo, CAMERA_INFO_TOPIC, self.caminfocb, 10
        )

        ############ TF BROADCASTER AND LISTENER ############
        self.tf_buffer = tf2_ros.buffer.Buffer()
        self.listener = tf2_ros.TransformListener(self.tf_buffer, self)
        # TransformBroadcaster publishes dynamic transforms on /tf
        self.br = tf2_ros.TransformBroadcaster(self)

        ############ CV BRIDGE AND TIMER ############
        self.bridge = CvBridge()
        self.timer = self.create_timer(IMAGE_PROCESSING_RATE, self.process_image)

        ############ STATE VARIABLES ############
        self.cv_image = None
        self.depth_image = None

        # Camera intrinsics (populated from CameraInfo).
        self.fx = None
        self.fy = None
        self.cx = None
        self.cy = None
        self.camera_info_received = False

        # Persistent track dictionary and exponential moving average filter for noise immunity
        self.ore_tracks = {ore_type: {} for ore_type in ORE_TYPES}
        self.ore_pos_filter = {}

        # Check GUI availability for cv2.imshow
        self.display_gui = 'DISPLAY' in os.environ and os.environ['DISPLAY'] != ''

        latched_qos = QoSProfile(
            depth=1,
            history=QoSHistoryPolicy.KEEP_LAST,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.active_package_id = 0
        self.picked_packages = set()
        self.picked_sub = self.create_subscription(Bool, '/package_picked', self.package_picked_cb, 10)
        self.picked_id_sub = self.create_subscription(
            Int32, '/package_picked_id', self.package_picked_id_cb, latched_qos
        )
        self.ebot_pkg_id_sub = self.create_subscription(
            Int32, '/ebot_package_id', self.ebot_package_id_cb, latched_qos
        )

        self.get_logger().info('Task 4B Perception node initialized successfully.')

    def ebot_package_id_cb(self, msg: Int32):
        new_id = int(msg.data)
        if new_id != self.active_package_id:
            self.active_package_id = new_id
            self.get_logger().info(f'Perception: active eBot package ID set to {new_id}')

    def package_picked_cb(self, msg: Bool):
        if msg.data and self.active_package_id in (1, 2):
            if self.active_package_id not in self.picked_packages:
                self.picked_packages.add(self.active_package_id)
                self.get_logger().info(
                    f'Perception: ore_package_{self.active_package_id} picked off deck confirmed.'
                )

    def package_picked_id_cb(self, msg: Int32):
        pkg_id = int(msg.data)
        if pkg_id in (1, 2) and pkg_id not in self.picked_packages:
            self.picked_packages.add(pkg_id)
            self.get_logger().info(f'Perception: ore_package_{pkg_id} picked off deck confirmed.')

    def colorimagecb(self, data):
        '''
        Callback function for the raw colour camera topic.
        Converts the ROS Image message into OpenCV BGR8 format.
        '''
        try:
            self.cv_image = self.bridge.imgmsg_to_cv2(data, desired_encoding='bgr8')
        except CvBridgeError as e:
            self.get_logger().error(f'CvBridge colour conversion error: {e}')

    def depthimagecb(self, data):
        '''
        Callback function for the aligned depth camera topic.
        Converts the ROS Image message into float32 array in metres.
        '''
        try:
            depth_raw = self.bridge.imgmsg_to_cv2(data, desired_encoding='passthrough')
            # Retain only positive finite depth values; clean invalid pixels to 0.0.
            self.depth_image = np.where(
                np.isfinite(depth_raw) & (depth_raw > 0.0),
                depth_raw,
                0.0
            )
        except CvBridgeError as e:
            self.get_logger().error(f'CvBridge depth conversion error: {e}')

    def caminfocb(self, data):
        '''
        Callback function for the camera calibration info topic.
        Stores the focal lengths and principal point from the intrinsic K matrix.
        '''
        self.fx = float(data.k[0])
        self.cx = float(data.k[2])
        self.fy = float(data.k[4])
        self.cy = float(data.k[5])

        if not self.camera_info_received:
            self.get_logger().info(
                f'Camera intrinsics loaded: fx={self.fx:.2f}, fy={self.fy:.2f}, '
                f'cx={self.cx:.2f}, cy={self.cy:.2f}'
            )
            self.camera_info_received = True

    def _match_detections_to_tracks(self, ore_type, candidates):
        '''
        Match candidate detections to persistent ore tracks for this ore type.
        Ensures consistent ID assignment (e.g., azurite_ore_1 vs azurite_ore_2),
        prioritizes plausible large contours over small noise,
        allows new tracks to be created when a second ore becomes visible later,
        and strictly prevents assigning the same detection to multiple tracks or swapping IDs.

        Args:
            ore_type (str): The ore type name.
            candidates (list): List of candidate dicts (or (u, v) tuples) detected in current frame.

        Returns:
            matches (list): List of (ore_id, (u, v)) tuples for matched active detections.
        '''
        tracks = self.ore_tracks[ore_type]
        matches = []
        max_allowed = MAX_EXPECTED_ORES.get(ore_type, 2)

        # Normalize candidates to list of dicts with 'centroid' and 'area'
        cand_list = []
        for c in candidates:
            if isinstance(c, dict):
                cand_list.append(c)
            else:
                cand_list.append({'centroid': c, 'area': 100.0, 'hsv': (0.0, 0.0, 0.0)})

        # Helper to score candidate priority: plausible ore sizes (MIN_CONTOUR_AREA..MAX_PLAUSIBLE_ORE_AREA)
        # are prioritized by area descending; oversized contours (> MAX_PLAUSIBLE_ORE_AREA) are deprioritized.
        def _priority_key(cand):
            a = cand['area']
            is_plausible = (MIN_CONTOUR_AREA <= a <= MAX_PLAUSIBLE_ORE_AREA)
            return (1 if is_plausible else 0, a)

        # 1. If no tracks exist yet for this ore type, initialize up to max_allowed
        if not tracks:
            # Sort candidates by plausible area descending to prioritize real ores over noise
            prioritized_cands = sorted(cand_list, key=_priority_key, reverse=True)
            initial_cands = prioritized_cands[:max_allowed]
            # Deterministic ordering for stable ID assignment (e.g. left-to-right)
            initial_cands.sort(key=lambda c: (c['centroid'][0], c['centroid'][1]))
            for idx, cand in enumerate(initial_cands, start=1):
                pt = cand['centroid']
                tracks[idx] = {'pixel': pt, 'area': cand['area']}
                matches.append((idx, pt))
                self.get_logger().info(
                    f'Discovered new ore track: {ore_type}_{idx} at pixel {pt} '
                    f'(area={cand["area"]:.1f})'
                )
            return matches

        # 2. Pairwise greedy matching between existing tracks and current candidate detections
        cost_matrix = []
        for track_id, t_info in tracks.items():
            last_u, last_v = t_info['pixel']
            for c_idx, cand in enumerate(cand_list):
                u, v = cand['centroid']
                dist = math.hypot(u - last_u, v - last_v)
                cost_matrix.append((dist, track_id, c_idx))

        cost_matrix.sort(key=lambda x: x[0])

        matched_track_ids = set()
        matched_cand_indices = set()

        for dist, track_id, c_idx in cost_matrix:
            if track_id not in matched_track_ids and c_idx not in matched_cand_indices:
                if dist <= MAX_MATCH_DISTANCE_PIXELS:
                    matched_track_ids.add(track_id)
                    matched_cand_indices.add(c_idx)
                    cand = cand_list[c_idx]
                    pt = cand['centroid']
                    tracks[track_id]['pixel'] = pt
                    tracks[track_id]['area'] = cand['area']
                    matches.append((track_id, pt))

        # 3. Create additional track if a second ore becomes visible later and limit not reached
        unmatched_cand_indices = [i for i in range(len(cand_list)) if i not in matched_cand_indices]
        if unmatched_cand_indices and len(tracks) < max_allowed:
            # Sort remaining candidates by plausible area descending
            unmatched_cands = [(i, cand_list[i]) for i in unmatched_cand_indices]
            unmatched_cands.sort(key=lambda pair: _priority_key(pair[1]), reverse=True)

            for c_idx, cand in unmatched_cands:
                if len(tracks) >= max_allowed:
                    break
                available_ids = [i for i in range(1, max_allowed + 1) if i not in tracks]
                if not available_ids:
                    break
                new_id = available_ids[0]
                pt = cand['centroid']
                tracks[new_id] = {'pixel': pt, 'area': cand['area']}
                matches.append((new_id, pt))
                matched_cand_indices.add(c_idx)
                self.get_logger().info(
                    f'Discovered additional ore track: {ore_type}_{new_id} at pixel {pt} '
                    f'(area={cand["area"]:.1f})'
                )

        return matches

    def process_image(self):
        '''
        Timer callback: detects ores, calculates top-center 3D positions in base_link,
        and broadcasts transforms on /tf while each ore is visible on the conveyor.
        '''
        # Ensure all camera data and intrinsics have arrived before processing.
        if (
            self.cv_image is None
            or self.depth_image is None
            or self.fx is None
            or self.fy is None
            or self.cx is None
            or self.cy is None
        ):
            return

        image = self.cv_image.copy()
        depth = self.depth_image
        height, width = depth.shape[:2]

        # 1. Detect all ores present in the colour frame with diagnostic logging.
        centers, detected_types, diag_info = detect_ores(image)

        # 2. Match detections to tracks for each ore type using candidate metadata.
        ore_matches = {}
        for ore_type in ORE_TYPES:
            candidates = diag_info.get(ore_type, {}).get('candidates', [])
            ore_matches[ore_type] = self._match_detections_to_tracks(ore_type, candidates)

        # 3. Diagnostic logging per requirements 4 and 8:
        # Reports candidate areas, centroids, HSV statistics, selected detections, and track IDs.
        diag_lines = []
        for ot in ORE_TYPES:
            cands = diag_info.get(ot, {}).get('candidates', [])
            cand_strs = [
                f"[cent=({c['centroid'][0]},{c['centroid'][1]}),area={c['area']:.0f},"
                f"hsv=({c['hsv'][0]:.0f},{c['hsv'][1]:.0f},{c['hsv'][2]:.0f})]"
                for c in cands
            ]
            cands_summary = ", ".join(cand_strs) if cand_strs else "none"

            matched = ore_matches.get(ot, [])
            selected_strs = [f"({u},{v})" for _, (u, v) in matched]
            selected_summary = ", ".join(selected_strs) if selected_strs else "none"

            track_strs = [f"{ot}_{tid}:({u},{v})" for tid, (u, v) in matched]
            tracks_summary = ", ".join(track_strs) if track_strs else "none"

            diag_lines.append(
                f"{ot}: candidates({len(cands)})=[{cands_summary}] | "
                f"selected=[{selected_summary}] | tracks=[{tracks_summary}]"
            )
        self.get_logger().info(f"[PERCEPTION DIAG] " + " | ".join(diag_lines), throttle_duration_sec=1.0)

        # Log raw HSV mask nonzero counts and pre-filtering contours for azurite and malachite
        raw_diag_lines = []
        for ot in ['azurite_ore', 'malachite_ore']:
            info = diag_info.get(ot, {})
            nz = info.get('raw_mask_nonzero', 0)
            raw_c = info.get('all_raw_contours', [])
            c_strs = [
                f"(cent=({c['centroid'][0]},{c['centroid'][1]}),area={c['area']:.1f},pass={'Y' if c['accepted'] else 'N'})"
                for c in raw_c
            ]
            c_summary = ", ".join(c_strs) if c_strs else "none"
            raw_diag_lines.append(f"{ot}: nonzero_px={nz} | raw_contours({len(raw_c)})=[{c_summary}]")
        self.get_logger().info(f"[RAW DIAG] " + " | ".join(raw_diag_lines), throttle_duration_sec=1.0)


        # Save camera frame, annotated frame, and raw masks to /tmp (throttled to every 2.0s) for visual debugging
        now_sec = self.get_clock().now().nanoseconds * 1e-9
        if now_sec - getattr(self, '_last_mask_save_sec', 0.0) >= 2.0:
            self._last_mask_save_sec = now_sec
            try:
                cv2.imwrite('/tmp/task2a_camera_frame.png', image)
                self.get_logger().info('Saved camera frame to /tmp/task2a_camera_frame.png')

                # Diagnostic annotated frame showing all candidates from detect_ores()
                annotated = image.copy()
                for ot in ORE_TYPES:
                    for c in diag_info.get(ot, {}).get('candidates', []):
                        u, v = c['centroid']
                        area = c['area']
                        cv2.circle(annotated, (u, v), 6, (0, 255, 255), 2)
                        label = f"{ot} ({u},{v}) a={area:.0f}"
                        cv2.putText(
                            annotated,
                            label,
                            (max(0, u - 50), max(15, v - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.38,
                            (0, 255, 255),
                            1,
                            cv2.LINE_AA
                        )
                cv2.imwrite('/tmp/task2a_annotated_frame.png', annotated)
                self.get_logger().info('Saved annotated frame to /tmp/task2a_annotated_frame.png')

                if 'raw_mask' in diag_info.get('azurite_ore', {}):
                    cv2.imwrite('/tmp/azurite_raw_mask.png', diag_info['azurite_ore']['raw_mask'])
                if 'raw_mask' in diag_info.get('malachite_ore', {}):
                    cv2.imwrite('/tmp/malachite_raw_mask.png', diag_info['malachite_ore']['raw_mask'])
            except Exception as e:
                self.get_logger().warn(f'Failed to save diagnostic frame/masks: {e}', throttle_duration_sec=5.0)

        # Report any cross-colour ambiguities per requirement 7
        if diag_info.get('ambiguities'):
            for ot1, pt1, ot2, pt2, dist in diag_info['ambiguities']:
                self.get_logger().warn(
                    f"[PERCEPTION AMBIGUITY] Potential cross-colour conflict ({dist:.1f}px) between "
                    f"{ot1} at {pt1} and {ot2} at {pt2}",
                    throttle_duration_sec=2.0
                )

        active_transforms = []

        # 4. Calculate 3D top-center positions and broadcast transforms for each matched active track.
        for ore_type in ORE_TYPES:
            matched_pairs = ore_matches[ore_type]

            for ore_id, (u, v) in matched_pairs:
                if not (0 <= u < width and 0 <= v < height):
                    continue

                # Sample depth patch around the top-face centroid (7x7 window).
                patch = depth[
                    max(0, v - 3):min(height, v + 4),
                    max(0, u - 3):min(width, u + 4)
                ]

                valid_depths = patch[np.isfinite(patch) & (patch > 0.0)]
                if valid_depths.size == 0:
                    continue

                # Median depth in metres.
                z = float(np.median(valid_depths))

                # Plausibility check: ore conveyor distance from mast camera.
                if z < 0.2 or z > 4.0:
                    continue

                # Back-project pixel centroid and depth into camera 3D optical frame.
                x = (float(u) - self.cx) * z / self.fx
                y = (float(v) - self.cy) * z / self.fy

                # Construct PointStamped in camera optical frame.
                point_camera = PointStamped()
                point_camera.header.stamp = self.get_clock().now().to_msg()
                point_camera.header.frame_id = CAMERA_OPTICAL_FRAME
                point_camera.point.x = float(x)
                point_camera.point.y = float(y)
                point_camera.point.z = float(z)

                # Transform point into base_link frame.
                try:
                    tf_to_base = self.tf_buffer.lookup_transform(
                        BASE_FRAME,
                        CAMERA_OPTICAL_FRAME,
                        rclpy.time.Time()
                    )
                    point_base = do_transform_point(point_camera, tf_to_base)
                except TransformException as ex:
                    self.get_logger().warn(
                        f'TF lookup {BASE_FRAME} -> {CAMERA_OPTICAL_FRAME} not ready: {ex}',
                        throttle_duration_sec=2.0
                    )
                    continue

                # Only publish transforms while each ore is on the conveyor (base_link Y < -0.20m).
                # Ores already placed in the cargo rover (base_link Y > +0.30m) must not be broadcast.
                if point_base.point.y > -0.20:
                    continue

                # Formulate TransformStamped for this ore.
                child_frame_id = f'{ore_type}_{ore_id}'
                t = TransformStamped()
                t.header.stamp = self.get_clock().now().to_msg()
                t.header.frame_id = BASE_FRAME
                t.child_frame_id = child_frame_id

                raw_x = float(point_base.point.x)
                raw_y = float(point_base.point.y)
                raw_z = float(point_base.point.z)

                # Filter depth/camera sensor noise using exponential moving average
                if child_frame_id in self.ore_pos_filter:
                    fx, fy, fz = self.ore_pos_filter[child_frame_id]
                    if math.hypot(raw_x - fx, raw_y - fy) < 0.06:
                        raw_x = 0.70 * fx + 0.30 * raw_x
                        raw_y = 0.70 * fy + 0.30 * raw_y
                        raw_z = 0.70 * fz + 0.30 * raw_z
                self.ore_pos_filter[child_frame_id] = (raw_x, raw_y, raw_z)

                t.transform.translation.x = float(raw_x)
                t.transform.translation.y = float(raw_y)
                t.transform.translation.z = float(raw_z)

                # Identity orientation: only translation represents the top-center position.
                t.transform.rotation.x = 0.0
                t.transform.rotation.y = 0.0
                t.transform.rotation.z = 0.0
                t.transform.rotation.w = 1.0

                active_transforms.append(t)

                # Annotate for visual feedback if GUI is open.
                cv2.circle(image, (u, v), 5, (0, 0, 255), -1)
                cv2.putText(
                    image,
                    child_frame_id,
                    (u - 30, v - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (255, 255, 255),
                    1
                )

        # Broadcast ore_package_{1|2} TF while that unpicked package is on the eBot beside the arm
        pkg_id = self.active_package_id
        if pkg_id in (1, 2) and pkg_id not in self.picked_packages:
            pkg_frame = f'ore_package_{pkg_id}'
            try:
                t_ebot = self.tf_buffer.lookup_transform(BASE_FRAME, 'ebot_base_link', rclpy.time.Time())
                ex = t_ebot.transform.translation.x
                ey = t_ebot.transform.translation.y
                ez = t_ebot.transform.translation.z
                # Check if eBot is beside the arm (nominal X ≈ 0.60m, Y ≈ 0.035m)
                if 0.35 < ex < 0.85 and abs(ey) < 0.30:
                    if pkg_frame in self.ore_pos_filter:
                        pfx, pfy, pfz = self.ore_pos_filter[pkg_frame]
                        if math.hypot(ex - pfx, ey - pfy) < 0.05:
                            ex = 0.75 * pfx + 0.25 * ex
                            ey = 0.75 * pfy + 0.25 * ey
                    self.ore_pos_filter[pkg_frame] = (ex, ey, ez + 0.7512)

                    t_pkg = TransformStamped()
                    t_pkg.header.stamp = self.get_clock().now().to_msg()
                    t_pkg.header.frame_id = BASE_FRAME
                    t_pkg.child_frame_id = pkg_frame
                    t_pkg.transform.translation.x = float(ex)
                    t_pkg.transform.translation.y = float(ey)
                    t_pkg.transform.translation.z = float(ez + 0.7512)
                    t_pkg.transform.rotation.x = 0.0
                    t_pkg.transform.rotation.y = 0.0
                    t_pkg.transform.rotation.z = 0.0
                    t_pkg.transform.rotation.w = 1.0
                    active_transforms.append(t_pkg)
            except Exception:
                pass

        # 4. Broadcast all active transforms simultaneously on /tf.
        # Only visible, currently detected ores are broadcasted (no fabricated positions).
        for t in active_transforms:
            self.br.sendTransform(t)

        # Throttled status log
        if active_transforms:
            frames_str = ', '.join(t.child_frame_id for t in active_transforms)
            self.get_logger().info(
                f'Broadcasting {len(active_transforms)} ore TF(s): [{frames_str}]',
                throttle_duration_sec=5.0
            )

        # 5. Visual debugging display (safely guarded against headless environments).
        if self.display_gui:
            try:
                cv2.imshow('Task 2A Perception - Ore Detection', image)
                cv2.waitKey(1)
            except cv2.error:
                self.display_gui = False


##################### MAIN FUNCTION #######################

def main(args=None):
    '''
    Main function to initialize and spin the Task 4B Perception node.
    '''
    rclpy.init(args=args)
    node = Task4BPerception()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()