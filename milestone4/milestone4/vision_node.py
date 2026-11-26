"""Camera perception for the F1Tenth car (OpenCV color + depth).

Turns what the RealSense D435i sees into a LiDAR-style scan on vision/scan,
so the navigation and safety nodes can fuse it with the real LiDAR.

Two camera estimates are combined (the closest one wins in each direction):

1. Color (OpenCV). Our track has a bright floor and dark walls/obstacles, so:
     - GaussianBlur to reduce noise
     - convert BGR to HSV
     - threshold the HSV image (inRange) to get a "floor" mask
     - Laplacian edge detection (filter2D) + threshold, so obstacle outlines
       cut into the floor mask
     - bitwise AND and morphology (open/close) to clean the mask
   In each image column, the lowest pixel that is NOT floor is where an
   obstacle touches the floor. The floor is flat and we know the camera
   height, so that pixel's row tells us how far away the obstacle is.

2. Depth. In each column, the closest depth point that is above the floor.

Subscribed topics:
    /camera/camera/color/image_raw        (sensor_msgs/Image, bgr8)
    /camera/camera/color/camera_info      (sensor_msgs/CameraInfo)
    /camera/camera/depth/image_rect_raw   (sensor_msgs/Image, 16UC1 in mm)
    /camera/camera/depth/camera_info      (sensor_msgs/CameraInfo)

Published topics:
    vision/scan         (sensor_msgs/LaserScan) fused camera scan
    vision/debug_image  (sensor_msgs/Image, bgr8) floor mask overlay for tuning
"""

import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image, LaserScan


# Only keep the newest camera frame and allow dropped frames
CAMERA_QOS = QoSProfile(
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
    reliability=ReliabilityPolicy.BEST_EFFORT,
)

# Laplacian edge kernel 
LAPLACIAN_KERNEL = np.array([[0, 1, 0],
                             [1, -4, 1],
                             [0, 1, 0]], dtype=np.float32)


class VisionNode(Node):
    """Build a virtual scan from the camera using OpenCV floor detection and depth."""

    def __init__(self):
        """Set up settings, topics and the publish timer."""

        super().__init__('vision_node')

        self.bridge = CvBridge()

        # Camera topics
        self.declare_parameter('color_topic', '/camera/camera/color/image_raw')
        self.declare_parameter('color_info_topic', '/camera/camera/color/camera_info')
        self.declare_parameter('depth_topic', '/camera/camera/depth/image_rect_raw')
        self.declare_parameter('depth_info_topic', '/camera/camera/depth/camera_info')

        color_topic = self.get_parameter('color_topic').get_parameter_value().string_value
        color_info_topic = self.get_parameter('color_info_topic').get_parameter_value().string_value
        depth_topic = self.get_parameter('depth_topic').get_parameter_value().string_value
        depth_info_topic = self.get_parameter('depth_info_topic').get_parameter_value().string_value

        # Which camera estimates to use
        self.use_color = True
        self.use_depth = True

        # Camera mounting
        # Height of the middle of the lens above the floor in meters.
        self.camera_height = 0.25
        # How far the camera is tilted down (degrees). 0 = looking straight ahead.
        self.camera_pitch = np.radians(0.0)

        # Color OpenCV settings
        # Shrink the image first so it runs fast 
        self.scale = 0.5
        # Gaussian blur kernel size (must be odd)
        self.blur_size = 5
        # HSV range that counts as floor. OpenCV uses hue 0-179, saturation and value 0-255.
        # The floor is bright, so the main setting is the minimum value (brightness).
        
        self.floor_lower = np.array([0, 0, 120], dtype=np.uint8)
        self.floor_upper = np.array([179, 255, 255], dtype=np.uint8)
        # Edge detection
        self.use_edges = True
        self.edge_threshold = 40
        # Size of the open/close cleanup (pixels in the shrunk image)
        self.morph_size = 5

        # Depth settings 
        # Points less than this far above the floor are floor, not obstacles
        self.floor_margin = 0.04
        # Ignore points more than this far above the camera
        self.max_height_above_camera = 0.30
        # Use every Nth depth pixel
        self.pixel_step = 4
        # A column needs at least this many obstacle pixels to count
        self.min_hits = 3

        # D435i works from about 0.3 m to 3 m (slide 4)
        self.min_range = 0.3
        self.max_range = 3.0

        # Output 
        self.num_beams = 160
        self.publish_rate = 15.0
        # Ignore an estimate older than this (seconds)
        self.estimate_timeout = 0.3

        # Debug image for tuning 
        self.publish_debug = True
        self.debug_every = 3

        # State Variables
        self.color_intrinsics = None  # (fx, fy, cx, cy) at full size
        self.depth_intrinsics = None
        self.half_fov = None
        self.color_estimate = None  # (bearings, ranges, time)
        self.depth_estimate = None
        self.color_frames = 0

        self.scan_publisher = self.create_publisher(LaserScan, 'vision/scan', 10)
        self.debug_publisher = self.create_publisher(Image, 'vision/debug_image', 10)

        self.create_subscription(CameraInfo, color_info_topic, self.color_info_callback, CAMERA_QOS)
        self.create_subscription(CameraInfo, depth_info_topic, self.depth_info_callback, CAMERA_QOS)
        self.create_subscription(Image, color_topic, self.color_callback, CAMERA_QOS)
        self.create_subscription(Image, depth_topic, self.depth_callback, CAMERA_QOS)

        self.timer = self.create_timer(1.0 / self.publish_rate, self.publish_scan)

        self.get_logger().info('Vision node started. Color: ' + color_topic + ' | Depth: ' + depth_topic)

   
    #camera info

    def update_half_fov(self, fx, cx, width):
        """Keep the widest half field of view we have seen."""

        half = float(np.arctan2(max(cx, width - cx), fx))

        if self.half_fov is None or half > self.half_fov:
            self.half_fov = half

    def color_info_callback(self, msg):
        """Store the color camera's focal lengths and image center."""

        if msg.k[0] > 0.0 and msg.k[4] > 0.0:
            self.color_intrinsics = (float(msg.k[0]), float(msg.k[4]), float(msg.k[2]), float(msg.k[5]))
            self.update_half_fov(float(msg.k[0]), float(msg.k[2]), float(msg.width))

    def depth_info_callback(self, msg):
        """Store the depth camera's focal lengths and image center."""

        if msg.k[0] > 0.0 and msg.k[4] > 0.0:
            self.depth_intrinsics = (float(msg.k[0]), float(msg.k[4]), float(msg.k[2]), float(msg.k[5]))
            self.update_half_fov(float(msg.k[0]), float(msg.k[2]), float(msg.width))

   #Geometry

    def floor_hit(self, u, v, fx, fy, cx, cy):
        """Where does the ray through pixel (u, v) hit the floor

        Args:
            u, v: pixel column and row (numpy arrays).
            fx, fy, cx, cy: camera intrinsics for that image size.

        Returns:
            (bearings, ranges): direction (radians, positive = left) and distance
            (meters) along the floor. Range is inf if the ray never hits the floor.
        """

        dx = (u - cx) / fx
        dy = (v - cy) / fy

        cos_p = np.cos(self.camera_pitch)
        sin_p = np.sin(self.camera_pitch)

        # Ray direction in a level frame (down and forward parts)
        down = dy * cos_p + sin_p
        forward = -dy * sin_p + cos_p

        hits = down > 1e-6

        with np.errstate(divide='ignore', invalid='ignore'):
            t = self.camera_height / down
            x = dx * t
            z = forward * t

        ranges = np.where(hits, np.sqrt(x * x + z * z), np.inf)
        bearings = np.where(hits, np.arctan2(-x, z), 0.0)

        return bearings, ranges

    # color estimates

    def make_floor_mask(self, small):
        """Find the floor in a (shrunk) BGR image using OpenCV.

        Returns:
            (floor_mask, blurred): floor_mask is 255 where the floor is.
        """

        # 1. Blur to reduce noise (slide 23)
        blurred = cv2.GaussianBlur(small, (self.blur_size, self.blur_size), 0)

        # 2. BGR to HSV and threshold to the bright floor (slides 18, 20, 26)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        floor = cv2.inRange(hsv, self.floor_lower, self.floor_upper)

        # 3. Edge detection (slides 24-25): strong edges are obstacle outlines, not floor
        if self.use_edges:
            gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
            edges = cv2.filter2D(gray, cv2.CV_16S, LAPLACIAN_KERNEL)
            edges = cv2.convertScaleAbs(edges)
            _, edges = cv2.threshold(edges, self.edge_threshold, 255, cv2.THRESH_BINARY)
            edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))

            # floor and (not edge) (slide 19)
            floor = cv2.bitwise_and(floor, cv2.bitwise_not(edges))

        # 4. remove small specks, then fill small holes
        kernel = np.ones((self.morph_size, self.morph_size), np.uint8)
        floor = cv2.morphologyEx(floor, cv2.MORPH_OPEN, kernel)
        floor = cv2.morphologyEx(floor, cv2.MORPH_CLOSE, kernel)

        return floor, blurred

    def color_callback(self, msg):
        """Run the OpenCV pipeline on one color frame and store the estimate."""

        if not self.use_color:
            return

        if self.color_intrinsics is None:
            self.get_logger().warn('Waiting for color camera_info', throttle_duration_sec=2.0)
            return

        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except CvBridgeError as error:
            self.get_logger().error('CvBridge error: ' + str(error))
            return

        if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or min(frame.shape[:2]) < 2:
            self.get_logger().warn('Skipping invalid color frame', throttle_duration_sec=2.0)
            return

        self.color_frames += 1

        # Shrink the image and the intrinsics by the same amount
        small = cv2.resize(frame, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        fx, fy, cx, cy = self.color_intrinsics
        fx = fx * self.scale
        fy = fy * self.scale
        cx = cx * self.scale
        cy = cy * self.scale

        floor, blurred = self.make_floor_mask(small)

        height, width = floor.shape
        rows = np.arange(height)
        cols = np.arange(width)

        # Only rows that look below the horizon can touch the floor
        dy = (rows - cy) / fy
        down = dy * np.cos(self.camera_pitch) + np.sin(self.camera_pitch)

        obstacle = floor == 0
        obstacle[down <= 0.02, :] = False

        # Lowest obstacle pixel in each column = where the obstacle meets the floor
        row_index = np.where(obstacle, rows[:, None], -1)
        bottom = row_index.max(axis=0)
        found = bottom >= 0

        # The floor pixel just below the obstacle is the contact point
        contact_v = np.minimum(bottom + 1, height - 1).astype(np.float64)
        bearings, ranges = self.floor_hit(cols.astype(np.float64), contact_v, fx, fy, cx, cy)

        ranges[~found] = np.inf
        ranges[(ranges < self.min_range) | (ranges > self.max_range)] = np.inf

        self.color_estimate = (bearings, ranges, time.monotonic())

        # Debug image
        if self.publish_debug and self.color_frames % self.debug_every == 0:
            overlay = blurred.copy()
            green = np.zeros_like(overlay)
            green[:, :] = (0, 255, 0)
            floor_pixels = floor > 0
            overlay[floor_pixels] = cv2.addWeighted(overlay, 0.6, green, 0.4, 0)[floor_pixels]

            for col in range(0, width, 4):
                if found[col] and np.isfinite(ranges[col]):
                    cv2.circle(overlay, (int(col), int(bottom[col])), 2, (0, 0, 255), -1)

            try:
                debug_msg = self.bridge.cv2_to_imgmsg(overlay, encoding='bgr8')
                debug_msg.header = msg.header
                self.debug_publisher.publish(debug_msg)
            except CvBridgeError as error:
                self.get_logger().error('CvBridge error: ' + str(error))

  #depth estimates

    def depth_callback(self, msg):
        """Find the closest above-floor depth point in each column and store it."""

        if not self.use_depth:
            return

        if self.depth_intrinsics is None:
            self.get_logger().warn('Waiting for depth camera_info', throttle_duration_sec=2.0)
            return

        try:
            depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
        except CvBridgeError as error:
            self.get_logger().error('CvBridge error: ' + str(error))
            return

        if depth is None or depth.ndim != 2 or depth.size == 0 or depth.shape != (msg.height, msg.width):
            self.get_logger().warn('Skipping invalid depth frame', throttle_duration_sec=2.0)
            return

        depth = np.array(depth, dtype=np.float32, copy=True)

        # 16-bit depth is in millimeters
        if msg.encoding == '16UC1' or msg.encoding == 'mono16':
            depth = depth * 0.001

        depth[~np.isfinite(depth)] = 0.0

        fx, fy, cx, cy = self.depth_intrinsics
        step = self.pixel_step

        depth = depth[::step, ::step]
        rows = np.arange(0, msg.height, step)[:depth.shape[0]].astype(np.float32)
        cols = np.arange(0, msg.width, step)[:depth.shape[1]].astype(np.float32)

        cos_p = np.cos(self.camera_pitch)
        sin_p = np.sin(self.camera_pitch)

        # 3D position of each pixel in a level frame
        y_cam = (rows[:, None] - cy) * depth / fy
        x = (cols[None, :] - cx) * depth / fx
        below = y_cam * cos_p + depth * sin_p
        forward = -y_cam * sin_p + depth * cos_p

        valid = (depth >= self.min_range) & (depth <= self.max_range)
        above_floor = below < (self.camera_height - self.floor_margin)
        not_too_high = below > -self.max_height_above_camera
        obstacle = valid & above_floor & not_too_high

        horizontal = np.sqrt(x * x + forward * forward)
        masked = np.where(obstacle, horizontal, np.inf)
        hits = np.count_nonzero(obstacle, axis=0)

        # Take the min_hitsth closest point so one noisy pixel can't fake an obstacle
        k = self.min_hits - 1

        if masked.shape[0] > k:
            ranges = np.partition(masked, k, axis=0)[k]
        else:
            ranges = np.min(masked, axis=0)

        ranges[hits < self.min_hits] = np.inf

        bearings = np.arctan2(cx - cols, fx).astype(np.float64)

        self.depth_estimate = (bearings, ranges.astype(np.float64), time.monotonic())

    

    def publish_scan(self):
        """Combine the color and depth estimates into one LaserScan and publish it."""

        if self.half_fov is None:
            return

        now = time.monotonic()

        angle_min = -self.half_fov
        increment = 2.0 * self.half_fov / (self.num_beams - 1)
        ranges = np.full(self.num_beams, np.inf)
        used = []

        estimates = [
            ('color', self.color_estimate, self.use_color),
            ('depth', self.depth_estimate, self.use_depth),
        ]

        for name, estimate, enabled in estimates:

            if not enabled or estimate is None:
                continue

            bearings, values, stamp = estimate

            if now - stamp > self.estimate_timeout:
                continue

            good = np.isfinite(values) & np.isfinite(bearings)
            index = np.round((bearings[good] - angle_min) / increment).astype(int)
            inside = (index >= 0) & (index < self.num_beams)

            # Closest reading wins in each direction
            np.minimum.at(ranges, index[inside], values[good][inside])
            used.append(name)

        if len(used) == 0:
            self.get_logger().warn('No fresh camera data', throttle_duration_sec=2.0)
            return

        scan = LaserScan()
        scan.header.stamp = self.get_clock().now().to_msg()
        scan.header.frame_id = 'camera_link'
        scan.angle_min = float(angle_min)
        scan.angle_max = float(angle_min + increment * (self.num_beams - 1))
        scan.angle_increment = float(increment)
        scan.range_min = float(self.min_range)
        scan.range_max = float(self.max_range)
        scan.ranges = [float(r) for r in ranges]

        self.scan_publisher.publish(scan)

        # Debug: closest thing within 10 degrees of straight ahead
        angles = angle_min + np.arange(self.num_beams) * increment
        front = ranges[np.abs(angles) < np.radians(10.0)]
        front = front[np.isfinite(front)]

        if len(front) > 0:
            text = str(round(float(np.min(front)), 2)) + ' m'
        else:
            text = 'nothing'

        self.get_logger().info(
            'Camera scan (' + ' + '.join(used) + '), closest in front: ' + text,
            throttle_duration_sec=1.0)


def main(args=None):
    """Run the vision node."""

    rclpy.init(args=args)
    node = VisionNode()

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
