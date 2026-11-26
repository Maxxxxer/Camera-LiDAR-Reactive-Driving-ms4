"""Navigate from LiDAR scans using disparity extension and target selection.

The ROS node subscribes to ``scan``, chooses a collision-padded direction in
the forward field of view, and publishes requested Ackermann commands on
``nav``. A watchdog publishes zero speed when LiDAR input becomes stale.
The camera's virtual scan (``vision/scan``) is merged into the LiDAR ranges
before planning, so the car steers around obstacles either sensor sees.
"""

import time
from typing import Optional

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import LaserScan
from ackermann_msgs.msg import AckermannDriveStamped


SCAN_QOS = QoSProfile(
    depth=1,
    reliability=ReliabilityPolicy.BEST_EFFORT
)


class GapFollowNode(Node):
    """Choose a LiDAR target and publish navigation commands on ``nav``.

    Subscriptions:
        ``scan`` (``sensor_msgs/LaserScan``): Current LiDAR ranges.
        ``vision/scan`` (``sensor_msgs/LaserScan``): Virtual scan from the
        camera.

    Publishers:
        ``nav`` (``ackermann_msgs/AckermannDriveStamped``): Requested vehicle
        speed and steering angle.

    Side Effects:
        Publishes a command for every valid scan and zero speed while scan input
        is missing, invalid, or stale.
    """

    def __init__(self) -> None:
        """Create ROS interfaces and initialize navigation state.

        Returns:
            None.

        Side Effects:
            Creates the scan subscription, navigation publisher, and watchdog
            timer.
        """
        super().__init__('disparity_navigation')

        self.publisher_ = self.create_publisher(
            AckermannDriveStamped, 'nav', 10
        )

        self.scan_subscription = self.create_subscription(
            LaserScan, 'scan', self.scan_callback, SCAN_QOS
        )

        # Camera fusion
        # True = merge the camera's virtual scan into the LiDAR ranges
        self.use_vision: bool = True
        # Ignore camera data older than this (seconds) and use LiDAR only
        self.vision_timeout: float = 0.5
        # Only log camera detections that are this much closer than the LiDAR (meters)
        self.vision_log_difference: float = 0.10
        self.vision_scan: Optional[LaserScan] = None
        self.last_vision_time: Optional[float] = None

        self.vision_subscription = self.create_subscription(
            LaserScan, 'vision/scan', self.vision_callback, SCAN_QOS
        )

        # Driving speeds
        self.max_speed: float = 1.2

        # Disparity extension
        self.disparity_threshold: float = 0.20
        self.car_width: float = 0.35
        self.safety_margin: float = 0.13
        self.max_range: float = 2.0

        # Steering
        self.steering_gain: float = 1.0
        self.max_steering: float = float(np.radians(20.0))

        # Side-wall avoidance settings
        self.side_safe_distance: float = 0.27
        self.side_release_distance: float = 0.27
        self.side_hard_distance: float = 0.15
        self.side_min_angle: float = float(np.radians(90.0))
        self.side_max_angle: float = float(np.radians(135.0))
        self.side_min_correction: float = float(np.radians(2.0))
        self.side_max_correction: float = float(np.radians(5.0))
        # Select how steering responds when the side-wall check is triggered.
        # Correction takes priority when both options are enabled.
        self.enable_side_steering_correction: bool = False
        self.enable_side_turn_cancellation: bool = True

        # Target and speed selection
        self.half_fov: float = float(np.radians(90.0))
        self.target_tolerance: float = 0.00
        self.min_target_distance: float = 0.35

        # Scan state
        self.angles: Optional[np.ndarray] = None
        self.scan_geometry: Optional[tuple[int, float, float]] = None
        self.forward_mask: Optional[np.ndarray] = None

        self.previous_target: Optional[float] = None
        self.side_avoidance_side: Optional[float] = None
        self.last_scan_time: Optional[float] = None
        self.scan_timeout: float = 0.5

        # Logging
        self.stop_reason: Optional[str] = None
        self.last_log_times: dict[str, float] = {}

        self.watchdog_timer = self.create_timer(
            0.05, self.watchdog
        )

    def vision_callback(self, msg: LaserScan) -> None:
        """Store the latest virtual scan from the camera.

        Args:
            msg: Virtual LaserScan published by the vision node.

        Returns:
            None.
        """

        self.vision_scan = msg
        self.last_vision_time = time.monotonic()

    def fuse_vision(
        self,
        ranges: np.ndarray,
        angles: np.ndarray,
    ) -> int:
        """Merge the camera's virtual scan into LiDAR ranges (closest reading wins).

        Args:
            ranges: Mutable LiDAR range array (changed in place).
            angles: Bearing of every LiDAR beam in radians.

        Returns:
            Number of beams where the camera saw something clearly closer
            than the LiDAR (used for logging).

        Side Effects:
            Replaces LiDAR readings with closer camera readings.
        """

        if (
            not self.use_vision
            or self.vision_scan is None
            or self.last_vision_time is None
        ):
            return 0

        if time.monotonic() - self.last_vision_time > self.vision_timeout:
            self.log_status(
                'vision_stale',
                'Camera scan is stale; using LiDAR only',
                warning=True,
                interval=5.0
            )
            return 0

        vision = self.vision_scan
        vision_ranges = np.asarray(vision.ranges, dtype=float)

        if len(vision_ranges) == 0 or vision.angle_increment <= 0.0:
            return 0

        # LiDAR beams that fall inside the camera's field of view
        in_view = np.flatnonzero(
            (angles >= vision.angle_min) & (angles <= vision.angle_max)
        )

        if len(in_view) == 0:
            return 0

        # Matching camera beam for each of those LiDAR beams
        vision_index = np.round(
            (angles[in_view] - vision.angle_min) / vision.angle_increment
        ).astype(int)
        vision_index = np.clip(vision_index, 0, len(vision_ranges) - 1)

        camera = vision_ranges[vision_index]
        lidar = ranges[in_view]

        # Use the camera reading where it saw something and it is closer
        # (or the LiDAR reading was invalid)
        closer = (
            np.isfinite(camera)
            & (camera > 0.0)
            & ((lidar <= 0.0) | (camera < lidar))
        )

        much_closer = closer & (
            (lidar <= 0.0) | (camera < lidar - self.vision_log_difference)
        )

        ranges[in_view[closer]] = camera[closer]

        return int(np.count_nonzero(much_closer))

    def get_lidar_data(self, scan_msg: LaserScan) -> np.ndarray:
        """Convert a ROS LiDAR scan into finite ranges used by navigation.

        Args:
            scan_msg: Current LiDAR scan and its supported range limits.

        Returns:
            A copied NumPy range array. Invalid returns are zero and positive
            infinity is replaced by ``scan_msg.range_max``.

        Side Effects:
            None; ``scan_msg`` is not modified.
        """

        ranges = np.asarray(
            scan_msg.ranges, dtype=float
        ).copy()

        ranges = np.nan_to_num(
            ranges,
            nan=0.0,
            posinf=scan_msg.range_max,
            neginf=0.0
        )

        ranges[
            (ranges < scan_msg.range_min)
            | (ranges > scan_msg.range_max)
        ] = 0.0

        return ranges

    def extend_disparities(
        self,
        ranges: np.ndarray,
        angle_increment: float,
    ) -> None:
        """Extend close obstacle edges into farther LiDAR directions.

        Args:
            ranges: Mutable finite range array to pad around obstacles.
            angle_increment: Angular separation between adjacent beams in
                radians.

        Returns:
            None.

        Side Effects:
            Replaces affected values in ``ranges`` with the nearer distance.
        """

        original = ranges.copy()

        clearance = (
            self.car_width / 2.0 + self.safety_margin
        )

        for i in range(len(original) - 1):
            first = original[i]
            second = original[i + 1]

            if (
                first <= 0.0
                or second <= 0.0
                or abs(first - second) <= self.disparity_threshold
            ):
                continue

            closer = min(first, second)

            extension_angle = np.arctan2(
                clearance, closer
            )

            beams = int(
                np.ceil(extension_angle / angle_increment)
            )

            if first < second:
                start = i + 1
                end = min(len(ranges), start + beams)
            else:
                end = i + 1
                start = max(0, end - beams)

            ranges[start:end] = np.minimum(
                ranges[start:end],
                closer
            )

    def side_check(
        self,
        steering: float,
        full_ranges: np.ndarray,
    ) -> tuple[str, Optional[float], Optional[float], str]:
        """Check for a side wall and maintain avoidance until it is released.

        Args:
            steering: Proposed steering angle in radians.
            full_ranges: Processed ranges for the complete LiDAR scan.

        Returns:
            Status, blocked-side sign, closest side distance, and diagnostic
            details. Positive side sign means left and negative means right.

        Side Effects:
            Latches the avoided side while its clearance is below the release
            distance and clears the latch after the wall moves farther away.
        """

        if self.angles is None:
            self.side_avoidance_side = None
            return 'clear', None, None, ''

        # Cancellation checks the direction of each requested turn. For a
        # straight command, keep checking a previously detected wall so its
        # latch can clear after the car moves away.
        if (
            self.enable_side_turn_cancellation
            and not self.enable_side_steering_correction
            and abs(steering) >= 1e-6
        ):
            checked_side = 1.0 if steering > 0.0 else -1.0
            distance_limit = (
                self.side_release_distance
                if self.side_avoidance_side == checked_side
                else self.side_safe_distance
            )
        elif self.side_avoidance_side is None:
            if abs(steering) < 1e-6:
                return 'clear', None, None, ''

            checked_side = 1.0 if steering > 0.0 else -1.0
            distance_limit = self.side_safe_distance
        else:
            checked_side = self.side_avoidance_side
            distance_limit = self.side_release_distance

        absolute_angles = np.abs(self.angles)
        side_sector = (
            (absolute_angles >= self.side_min_angle)
            & (absolute_angles <= self.side_max_angle)
            & (self.angles * checked_side > 0.0)
        )

        # Invalid readings converted to zero cannot trigger wall avoidance.
        observed_side = np.flatnonzero(
            side_sector & (full_ranges > 0.0)
        )

        if len(observed_side) == 0:
            self.side_avoidance_side = None
            return 'clear', None, None, ''

        index = int(
            observed_side[np.argmin(full_ranges[observed_side])]
        )
        closest_distance = float(full_ranges[index])

        if closest_distance > distance_limit:
            self.side_avoidance_side = None
            return 'clear', None, closest_distance, ''

        self.side_avoidance_side = checked_side
        direction = 'left' if checked_side > 0.0 else 'right'

        return (
            'blocked',
            checked_side,
            closest_distance,
            f'{direction} wall {closest_distance:.2f} m '
            f'at {np.degrees(self.angles[index]):+.1f} deg',
        )

    def side_avoidance_steering(
        self,
        requested_steering: float,
        blocked_side: float,
        obstacle_distance: float,
    ) -> float:
        """Create a bounded steering command away from a detected side wall.

        Args:
            requested_steering: Navigation steering before side correction.
            blocked_side: Positive for a left wall and negative for a right
                wall.
            obstacle_distance: Closest wall distance in metres.

        Returns:
            A steering angle directed away from the blocked side. Correction
            grows from 5 to 15 degrees as clearance falls from 30 to 15 cm.

        Side Effects:
            None.
        """

        closeness = float(
            np.clip(
                (
                    self.side_safe_distance
                    - obstacle_distance
                ) / (
                    self.side_safe_distance
                    - self.side_hard_distance
                ),
                0.0,
                1.0,
            )
        )

        correction = float(
            np.interp(
                closeness,
                [0.0, 1.0],
                [self.side_min_correction, self.side_max_correction],
            )
        )

        # Preserve an existing command away from the wall when it is stronger
        # than the distance-based correction. A command toward the wall does
        # not reduce the required avoidance magnitude.
        requested_away = max(
            0.0,
            -blocked_side * requested_steering,
        )
        away_magnitude = max(correction, requested_away)
        corrected = -blocked_side * away_magnitude

        return float(
            np.clip(
                corrected,
                -self.side_max_correction,
                self.side_max_correction,
            )
        )

    def choose_target(
        self,
        ranges: np.ndarray,
        angles: np.ndarray,
    ) -> tuple[Optional[int], float]:
        """Choose the middle of all max-range directions or a farthest direction.

        Args:
            ranges: Disparity-extended forward ranges in metres.
            angles: Bearing corresponding to each forward range in radians.

        Returns:
            The chosen array index and its distance. Returns ``(None, 0.0)``
            when no direction exceeds the minimum target distance.

        Side Effects:
            Reads previous-target state but does not modify it.
        """

        usable = (
            (ranges > self.min_target_distance)
            & (np.abs(angles) <= self.half_fov)
        )

        if not np.any(usable):
            return None, 0.0

        capped = np.minimum(ranges, self.max_range)
        best_distance = float(np.max(capped[usable]))
        reaches_max = best_distance >= self.max_range

        if reaches_max:
            # Center the full angular span of qualifying forward readings.
            # Keep the target on a qualifying beam if openings are separated.
            candidates = np.flatnonzero(
                usable & (ranges >= self.max_range)
            )
            candidate_angles = angles[candidates]
            midpoint = float(
                (np.min(candidate_angles) + np.max(candidate_angles)) / 2.0
            )
            index = int(
                candidates[np.argmin(np.abs(candidate_angles - midpoint))]
            )
            return index, float(ranges[index])

        candidates = np.flatnonzero(
            usable
            & (capped >= best_distance - self.target_tolerance)
        )

        # Prefer the previous direction when it is still a candidate.
        index = None

        if self.previous_target is not None:
            usable_indices = np.flatnonzero(usable)
            nearest = int(
                usable_indices[
                    np.argmin(
                        np.abs(
                            angles[usable_indices] - self.previous_target
                        )
                    )
                ]
            )

            if np.any(candidates == nearest):
                index = nearest

        if index is None:
            index = int(
                min(
                    candidates,
                    key=lambda i: (
                        abs(angles[i]) + (
                            0.5 * abs(angles[i] - self.previous_target)
                            if self.previous_target is not None
                            else 0.0
                        ),
                        abs(angles[i])
                    )
                )
            )

        return index, float(ranges[index])

    def log_status(
        self,
        key: str,
        message: str,
        warning: bool = False,
        interval: float = 2.0,
    ) -> None:
        """Rate-limit one category of diagnostic message.

        Args:
            key: Stable identifier for the message category.
            message: Text written to the ROS logger.
            warning: Use warning level when true and info level otherwise.
            interval: Minimum seconds between messages with the same key.

        Returns:
            None.

        Side Effects:
            May write a ROS log and updates the last-log timestamp for ``key``.
        """

        now = time.monotonic()
        previous = self.last_log_times.get(key)

        if (
            previous is not None
            and now - previous < interval
        ):
            return

        if warning:
            self.get_logger().warn(message)
        else:
            self.get_logger().info(message)

        self.last_log_times[key] = now

    def stop(
        self,
        scan_msg: Optional[LaserScan] = None,
        reason: str = 'Stop requested',
        details: Optional[str] = None,
    ) -> None:
        """Request zero speed and clear target history.

        Args:
            scan_msg: Source scan used for the command timestamp, if available.
            reason: Short stop category used for state and logging.
            details: Optional diagnostic explanation.

        Returns:
            None.

        Side Effects:
            Publishes zero speed, clears the previous target, and may log a
            rate-limited warning.
        """

        self.previous_target = None
        self.side_avoidance_side = None

        self.publish_command(
            scan_msg, 0.0, 0.0
        )

        if reason != self.stop_reason:
            message = f'Brake requested: {reason}'

            if details:
                message += f' ({details})'

            self.log_status(
                f'stop:{reason}',
                message,
                warning=True
            )

        self.stop_reason = reason

    def watchdog(self) -> None:
        """Stop when the first LiDAR scan is missing or later scans are stale.

        Returns:
            None.

        Side Effects:
            May publish a zero-speed command and warning.
        """

        if self.last_scan_time is None:
            self.stop(
                reason='Waiting for first LiDAR scan'
            )

        elif (
            time.monotonic() - self.last_scan_time
            > self.scan_timeout
        ):
            self.stop(
                reason='LiDAR scan timeout',
                details=(
                    f'No scan for >'
                    f'{self.scan_timeout:.2f} s'
                )
            )

    def publish_command(
        self,
        scan_msg: Optional[LaserScan],
        steering: float,
        speed: float,
    ) -> None:
        """Publish one steering and speed request on ``nav``.

        Args:
            scan_msg: Source scan for the command timestamp, or ``None``.
            steering: Requested steering angle in radians.
            speed: Requested speed in metres per second.

        Returns:
            None.

        Side Effects:
            Publishes an ``AckermannDriveStamped`` navigation command.
        """

        msg = AckermannDriveStamped()

        msg.header.stamp = (
            scan_msg.header.stamp
            if scan_msg is not None
            else self.get_clock().now().to_msg()
        )

        msg.header.frame_id = 'laser'

        msg.drive.steering_angle = float(steering)
        msg.drive.speed = float(speed)

        self.publisher_.publish(msg)

    def scan_callback(self, scan_msg: LaserScan) -> None:
        """Process one LiDAR scan and publish a navigation command.

        Args:
            scan_msg: Current LiDAR ranges and scan geometry.

        Returns:
            None.

        Side Effects:
            Updates scan and target state, then publishes a moving or stopped
            navigation command.
        """

        metadata = (
            scan_msg.angle_min,
            scan_msg.angle_increment,
            scan_msg.range_min,
            scan_msg.range_max
        )

        if (
            len(scan_msg.ranges) == 0
            or not np.all(np.isfinite(metadata))
            or scan_msg.angle_increment <= 0.0
            or scan_msg.range_min < 0.0
            or scan_msg.range_max <= scan_msg.range_min
        ):
            self.stop(
                scan_msg,
                reason='Invalid LiDAR scan'
            )
            return

        now = time.monotonic()

        if (
            self.last_scan_time is not None
            and now - self.last_scan_time > self.scan_timeout
        ):
            self.stop(
                scan_msg,
                reason='LiDAR scan timeout'
            )

        self.last_scan_time = now

        geometry = (
            len(scan_msg.ranges),
            scan_msg.angle_min,
            scan_msg.angle_increment
        )

        if geometry != self.scan_geometry:
            angles = (
                scan_msg.angle_min
                + np.arange(
                    len(scan_msg.ranges)
                ) * scan_msg.angle_increment
            )

            self.angles = np.arctan2(
                np.sin(angles),
                np.cos(angles)
            )

            self.forward_mask = (
                np.abs(self.angles) <= self.half_fov
            )

            self.scan_geometry = geometry
            self.previous_target = None
            self.side_avoidance_side = None

        full_ranges = self.get_lidar_data(
            scan_msg
        )

        # Merge the camera's virtual scan into the LiDAR ranges
        # (closest reading wins in each direction)
        camera_beams = self.fuse_vision(
            full_ranges,
            self.angles
        )

        if camera_beams > 0:
            self.log_status(
                'vision',
                'Camera saw something closer than the LiDAR on '
                + str(camera_beams) + ' beams',
                interval=2.0
            )

        extended_ranges = full_ranges.copy()

        self.extend_disparities(
            extended_ranges,
            scan_msg.angle_increment
        )

        forward_ranges = extended_ranges[
            self.forward_mask
        ]

        forward_angles = self.angles[
            self.forward_mask
        ]

        best_index, _ = self.choose_target(
            forward_ranges,
            forward_angles
        )

        if best_index is None:
            self.stop(
                scan_msg,
                reason='No usable navigation target'
            )
            return

        target_angle = float(
            forward_angles[best_index]
        )

        steering = float(
            np.clip(
                self.steering_gain * target_angle,
                -self.max_steering,
                self.max_steering
            )
        )

        (
            side_status,
            blocked_side,
            side_distance,
            side_details,
        ) = self.side_check(
            steering,
            full_ranges
        )

        side_avoidance_applied = False
        if (
            side_status == 'blocked'
            and blocked_side is not None
            and side_distance is not None
        ):
            if self.enable_side_steering_correction:
                steering = self.side_avoidance_steering(
                    steering,
                    blocked_side,
                    side_distance,
                )
                side_avoidance_applied = True
                response = (
                    f'steering away at '
                    f'{np.degrees(steering):+.1f} deg'
                )
            elif (
                self.enable_side_turn_cancellation
                and steering * blocked_side > 0.0
            ):
                steering = 0.0
                side_avoidance_applied = True
                response = 'turn cancelled; driving straight'
            else:
                response = (
                    f'original steering retained at '
                    f'{np.degrees(steering):+.1f} deg'
                )

            if side_avoidance_applied:
                self.previous_target = None

            self.log_status(
                'side_avoidance',
                f'Side wall: {side_details}; {response}',
                warning=True,
                interval=2.0
            )

        speed = self.max_speed

        if side_status != 'blocked' or not side_avoidance_applied:
            self.previous_target = target_angle

        self.publish_command(
            scan_msg,
            steering,
            speed
        )

        if self.stop_reason is not None:
            self.log_status(
                'resume',
                f'Navigation resumed at {speed:.2f} m/s'
            )

            self.stop_reason = None


def main(args: Optional[list[str]] = None) -> None:
    """Run disparity navigation and publish stop commands before shutdown.

    Args:
        args: Optional ROS command-line arguments.

    Returns:
        None.

    Side Effects:
        Initializes ROS, spins the node, publishes repeated zero-speed commands
        on exit, and shuts ROS down.
    """

    rclpy.init(args=args)

    node = GapFollowNode()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        if rclpy.ok():
            for _ in range(3):
                node.publish_command(
                    None, 0.0, 0.0
                )
                time.sleep(0.05)

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()