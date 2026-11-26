"""
Lap counter for the F1Tenth car that only uses the camera.

The logic:
    1. When the node starts, the car is sitting on the start line. We take a
       picture of what the camera sees there and remember it.
    2. While the car drives, we keep comparing what the camera sees now with
       that remembered picture.
    3. If the two pictures look very similar, the car is back at the start line.
    4. To avoid counting the same pass twice, a lap only counts if the car
       first left the start line and then came back to it.
    5. Once we have counted enough laps, we publish True on /race_finished so
       the rest of the system knows to stop the car.

How we compare pictures:
    We use ORB, which finds interesting spots in an image (corners, edges,
    patterns). We match the spots from the remembered picture with the spots in
    the current picture. Then RANSAC throws away the bad matches. Whatever
    matches are left are called "inliers". More inliers means the two pictures
    look more alike.

Subscribed topic:
    /camera/camera/color/image_raw  (sensor_msgs/Image, bgr8)

Published topic:
    /race_finished  (std_msgs/Bool)

How to use it:
    Put the car on the start line facing the way it will drive. Start the node.
    Wait for the log line that says the reference was captured. Then drive.
"""

from typing import List, Optional

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Bool


class VisionLapCounterNode(Node):
    """A ROS 2 node that counts laps by recognizing the start line view."""

    def __init__(self) -> None:
        """Set up the settings, the image matching tools, and the ROS topics."""

        super().__init__('vision_lap_counter_node')

        # CvBridge turns ROS images into OpenCV images so we can work on them
        self.bridge = CvBridge()

        # How many laps to run before we say the race is finished
        self.declare_parameter('target_laps', 3)

        # How many inliers we need to say that this is the start line
        self.declare_parameter('min_inliers', 25)

        # If inliers drop to this or lower, then we are away from the start
        self.declare_parameter('leave_inliers', 10)

        # How many frames in a row must look like the start before we trust it
        self.declare_parameter('confirm_frames', 3)

        # How many frames in a row must not look like the start before we say we left
        self.declare_parameter('leave_frames', 5)

        # The fastest a lap can possibly be (in seconds), Stops double counting.
        self.declare_parameter('min_lap_time', 5.0)

        # How many frames to ignore at the start so the camera exposure can settle
        self.declare_parameter('warmup_frames', 30)

        # How many interesting spots ORB should look for in each picture
        self.declare_parameter('n_features', 1000)

        # Read the settings into normal variables
        self.target_laps = int(self.get_parameter('target_laps').value)
        self.min_inliers = int(self.get_parameter('min_inliers').value)
        self.leave_inliers = int(self.get_parameter('leave_inliers').value)
        self.confirm_frames = int(self.get_parameter('confirm_frames').value)
        self.leave_frames = int(self.get_parameter('leave_frames').value)
        self.min_lap_time = float(self.get_parameter('min_lap_time').value)
        self.warmup_frames = int(self.get_parameter('warmup_frames').value)
        n_features = int(self.get_parameter('n_features').value)

        #image matching

        # ORB finds the relevant spots in an image
        self.orb = cv2.ORB_create(nfeatures=n_features)

        # The matcher compares spots from two images and finds the closest pairs
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

        # A match only counts if it is clearly better than the second best one
        # Smaller number = stricter
        self.ratio = 0.75

        # How many pixels off a match can be and still be treated as correct
        self.ransac_threshold = 6.0

        # hold the spots from the start line picture 
        self.reference_keypoints: Optional[List[cv2.KeyPoint]] = None
        self.reference_descriptors: Optional[np.ndarray] = None

      # things the node needs to remeber
        # How many camera frames we have received so far
        self.frames_seen = 0

        # How many laps we have counted so far
        self.lap_count = 0

        # True once the car has driven away from the start line
        # A lap can only be counted when this is True
        self.has_left_start = False

        # How many frames in a row looked like the start line
        self.match_streak = 0

        # How many frames in a row clearly did not look like the start line
        self.away_streak = 0

        # The time (in seconds) when we last counted a lap
        self.last_lap_time = self.get_clock().now().nanoseconds / 1e9

        # Turns True when we have reached the target number of laps
        self.finished = False


        # Camera images can arrive faster than we can process them, so we only keep the newest one and allow dropped messages (best effort)
        camera_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )

        # Listen to the RGB camera
        self.subscription = self.create_subscription(
            Image,
            '/camera/camera/color/image_raw',
            self.image_callback,
            camera_qos,
        )

        # Tell the rest of the system when the race is over/ publisher
        self.finish_publisher = self.create_publisher(
            Bool,
            '/race_finished',
            10
        )

        self.get_logger().info('Lap counter started. Target laps: ' + str(self.target_laps) + '. Keep the car still on the start line until the reference is captured.')
         

    def count_inliers(self, gray: np.ndarray) -> int:
        """
        Check how much the current picture looks like the start line picture.

        Parameters:
            gray: The current camera picture in grayscale (a 2D numpy array).

        Returns:
            The number of inliers. A bigger number means the picture looks more
            like the start line. Returns 0 if we cannot tell.
        """

        # Find the interesting spots in the current picture
        keypoints, descriptors = self.orb.detectAndCompute(gray, None)

        # If the picture is blank or has almost no detail, we cannot compare it
        if descriptors is None or len(keypoints) < 8:
            return 0

        # For every spot in the start picture, find its 2 closest spots in this picture
        pairs = self.matcher.knnMatch(self.reference_descriptors, descriptors, k=2)

        # Keep a match only if the best one is much closer than the second best
        
        good_matches = []
        for pair in pairs:
            if len(pair) < 2:
                continue
            best = pair[0]
            second_best = pair[1]
            if best.distance < self.ratio * second_best.distance:
                good_matches.append(best)

        # We need a handful of matches to do the next step reliably
        if len(good_matches) < 8:
            return 0

        # Get the (x, y) position of each matched spot in both pictures
        reference_points = np.float32(
            [self.reference_keypoints[m.queryIdx].pt for m in good_matches]
        ).reshape(-1, 1, 2)
        current_points = np.float32(
            [keypoints[m.trainIdx].pt for m in good_matches]
        ).reshape(-1, 1, 2)

        # RANSAC checks which matches all agree with each other (the same shift,
        # zoom, or tilt between the two pictures). Matches that disagree are
        # wrong, so they get thrown out. mask has a 1 for every match we keep.
        homography, mask = cv2.findHomography(
            reference_points, current_points, cv2.RANSAC, self.ransac_threshold
        )
        if homography is None or mask is None:
            return 0

        # The number of matches we kept is our score
        return int(mask.sum())

    def publish_finished(self) -> None:
        """Send True on /race_finished so the other nodes know to stop the car."""

        msg = Bool()
        msg.data = True
        self.finish_publisher.publish(msg)

    def image_callback(self, msg: Image) -> None:
        """
        Run every time a new camera picture arrives and update the lap count.

        Parameters:
            msg: The color image from the RealSense camera (bgr8 format).

        Returns:
            None.
        """
        # If the race is over, keep sending the finish signal. That way a node that starts listening late still receives it.
        if self.finished:
            self.publish_finished()
            return

        # Turn the ROS image into an OpenCV image
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except CvBridgeError as error:
            self.get_logger().error('CvBridge error: ' + str(error))
            return

        if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
            self.get_logger().warn('Skipping invalid color frame', throttle_duration_sec=2.0)
            return

        self.frames_seen += 1

        # Skip the first few frames. The camera exposure changes right after it starts, so those first pictures can be too dark or too bright.
        if self.frames_seen <= self.warmup_frames:
            return

        # Feature matching works on brightness only, so drop the color
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

       # 1. Remeber what the start line looks like at the beginnning
        if self.reference_descriptors is None:
            keypoints, descriptors = self.orb.detectAndCompute(gray, None)

            # If the view is too plain (like a blank wall) we cannot use it
            if descriptors is None or len(keypoints) < 50:
                self.get_logger().warn(
                    'Not enough detail in the start view. Put a poster or some '
                    'taped pattern near the start line so the camera can see it.'
                )
                return

            self.reference_keypoints = keypoints
            self.reference_descriptors = descriptors

            # Start the minimum lap time clock from now
            self.last_lap_time = self.get_clock().now().nanoseconds / 1e9

            self.get_logger().info(
                'Reference captured with ' + str(len(keypoints))
                + ' features. You can start driving now.'
            )
            return

        
        # 2. Compare the current picture to the start line picture
        
        inliers = self.count_inliers(gray)
        now = self.get_clock().now().nanoseconds / 1e9

        # Print the score now and then. This helps us pick good settings for min_inliers and leave_inliers when we test on the track.
        #if self.frames_seen % 15 == 0:
            # self.get_logger().info(
            #    'inliers: ' + str(inliers)
            #    + ' | laps: ' + str(self.lap_count)
            #    + ' | left start: ' + str(self.has_left_start)
            #)
            

        
        # 3. Decide if this frame looks like the start, or not
       
        if inliers >= self.min_inliers:
            # Looks like the start line
            self.match_streak += 1
            self.away_streak = 0
        elif inliers <= self.leave_inliers:
            # Clearly does not look like the start line
            self.away_streak += 1
            self.match_streak = 0
        else:
            # Somewhere in between. We are not sure, so we do not count it.
            self.match_streak = 0

        
        # 4. Check if the car has driven away from the start line
        # wait
        if not self.has_left_start and self.away_streak >= self.leave_frames:
            self.has_left_start = True

        
        # 5. Check if the car is back at the start line (a new lap)
        
        # Three things must all be true:
        #   - the car left the start line earlier
        #   - the last few frames in a row look like the start line
        #   - enough time has passed since the last lap
        enough_time_passed = (now - self.last_lap_time) >= self.min_lap_time

        if self.has_left_start and self.match_streak >= self.confirm_frames and enough_time_passed:
            self.lap_count += 1
            self.last_lap_time = now

            # The car has to drive away again before we can count another lap
            self.has_left_start = False
            self.away_streak = 0

            self.get_logger().info(
                'Lap completed! ' + str(self.lap_count) + ' / ' + str(self.target_laps)
                + ' (inliers: ' + str(inliers) + ')'
            )

            # 6. Stop the race if we reached the target number of laps
           
            if self.lap_count >= self.target_laps:
                self.get_logger().info('Target laps reached! Sending the finish signal.')
                self.finished = True
                self.publish_finished()


def main(args: Optional[List[str]] = None) -> None:
    """
    Start the lap counter node and keep it running until it is stopped.

    Parameters:
        args: Optional command line arguments for rclpy.

    Returns:
        None.
    """

    rclpy.init(args=args)
    node = VisionLapCounterNode()

    try:
        # spin keeps the node alive so it can keep receiving camera images
        rclpy.spin(node)
    except KeyboardInterrupt:
        
        pass
    finally:
        # Clean up so ROS shuts down properly
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
