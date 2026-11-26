"""Gate navigation commands with three-zone TTC safety checks (dynamic speed).

The node subscribes to ``scan``, ``nav``, ``vision/scan``, ``/race_finished``
and vehicle odometry, then publishes the final command on ``drive``.

Which sensor the TTC check uses is set by the ``safety_source`` parameter:
    fused  - LiDAR and camera merged, closest reading wins (default)
    camera - camera's virtual scan only (vision-based safety)
    lidar  - LiDAR only

Front, middle, and far angular zones use different TTC thresholds for
braking, speed reduction, and recovery. When the lap counter publishes
True on ``/race_finished``, the car stops for good.

Bench mode (parameter ``bench_mode``, default False) is only for testing on a
stand with the wheels off the ground: obstacle braking is replaced by
"would stop" log messages and the speed is capped at the minimum.
"""

import time
from typing import Optional

import numpy as np
import rclpy

from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions

from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool
from ackermann_msgs.msg import AckermannDriveStamped


SCAN_QOS = QoSProfile(
    depth=1,
    reliability=ReliabilityPolicy.BEST_EFFORT
)


class SafetyNode3Stage(Node):
    """Apply three-zone angle-dependent TTC braking to navigation commands.

    The narrow front zone is strictest, while progressively wider zones use
    shorter TTC thresholds. Braking remains active until consecutive scans
    satisfy every zone's recovery threshold.
    """

    # Front TTC thresholds
    TTC_FRONT_STOP = 0.8
    TTC_FRONT_RECOVER = 1.0
    TTC_FRONT_SLOW = 1.5

    # Middle-angle TTC thresholds
    TTC_MIDDLE_STOP = 0.5
    TTC_MIDDLE_RECOVER = 0.7
    TTC_MIDDLE_SLOW = 1.0

    # Far-angle TTC thresholds
    TTC_FAR_STOP = 0.3
    TTC_FAR_RECOVER = 0.4
    TTC_FAR_SLOW = 0.8

    # LiDAR observation regions
    FRONT_HALF_ANGLE = np.radians(5.0)
    MIDDLE_MAX_ANGLE = np.radians(35.0)
    MAX_TTC_ANGLE = np.radians(60.0)

    # Immediate front protection
    FRONT_STOP_DISTANCE = 0.35

    # Vehicle settings
    MAX_STEERING = np.radians(34.0)
    MIN_MOVING_SPEED = 0.7
    MIN_CLOSING_SPEED = 0.05

    # Recovery and sensor monitoring
    SAFE_SCANS_TO_RELEASE = 5
    SENSOR_TIMEOUT = 0.5
    MIN_OBSERVED_FRACTION = 0.5

    # Camera: ignore camera data older than this (seconds)
    VISION_TIMEOUT = 0.5

    # Hold the brake this long after starting (seconds) so the lap counter
    # can capture the start line view while the car is still
    STARTUP_HOLD = 3.0

    # Speed cap while bench_mode is on (m/s)
    BENCH_SPEED = 0.7

    # Logging
    WARNING_INTERVAL = 10.0

    def __init__(self) -> None:
        """Create ROS interfaces and initialize three-zone safety state.

        Returns:
            None.

        Side Effects:
            Creates the drive publisher, input subscriptions, and watchdog
            timer, then logs that the safety node has started.
        """
        super().__init__('safety_node_3_stage')

        # Odometry topic
        self.declare_parameter('odom_topic', '/odom')
        odom_topic = self.get_parameter('odom_topic').get_parameter_value().string_value

        # Bench mode
        # Obstacles are logged instead of braked for, and speed is capped.
        self.declare_parameter('bench_mode', False)
        self.bench_mode = self.get_parameter('bench_mode').get_parameter_value().bool_value

        # Which sensor the safety check uses: 'fused', 'camera' or 'lidar'
        self.declare_parameter('safety_source', 'fused')
        self.safety_source = self.get_parameter('safety_source').get_parameter_value().string_value

        if self.safety_source not in ('fused', 'camera', 'lidar'):
            self.get_logger().warn(
                'Unknown safety_source "' + self.safety_source + '", using fused'
            )
            self.safety_source = 'fused'

        self.drive_publisher = self.create_publisher(
            AckermannDriveStamped,
            'drive',
            10
        )

        self.scan_subscription = self.create_subscription(
            LaserScan,
            'scan',
            self.scan_callback,
            SCAN_QOS
        )

        self.odom_subscription = self.create_subscription(
            Odometry,
            odom_topic,
            self.odom_callback,
            SCAN_QOS
        )

        self.nav_subscription = self.create_subscription(
            AckermannDriveStamped,
            'nav',
            self.nav_callback,
            10
        )

        self.vision_subscription = self.create_subscription(
            LaserScan,
            'vision/scan',
            self.vision_callback,
            SCAN_QOS
        )

        self.race_finished_subscription = self.create_subscription(
            Bool,
            '/race_finished',
            self.race_finished_callback,
            10
        )

        # Cache the latest inputs required for each safety evaluation.
        self.scan: Optional[LaserScan] = None
        self.nav: Optional[AckermannDriveStamped] = None
        self.measured_speed: float = 0.0

        self.vision_scan: Optional[LaserScan] = None
        self.last_vision_time: Optional[float] = None

        self.last_scan_time: Optional[float] = None
        self.last_odom_time: Optional[float] = None
        self.last_nav_time: Optional[float] = None

        # Lap counter and startup state
        self.race_finished: bool = False
        self.start_time: float = time.monotonic()

        # Recovery requires several safe scans after any brake activation.
        self.brake_active: bool = True
        self.safe_scans: int = 0

        self.last_stop_reason: Optional[str] = None
        self.last_warning_time: float = 0.0

        self.watchdog_timer = self.create_timer(
            0.05,
            self.watchdog
        )

        self.get_logger().info(
            'Three-zone TTC SafetyNode started. Odometry topic: ' + odom_topic
            + '. Safety source: ' + self.safety_source
            + '. Holding brake for ' + str(self.STARTUP_HOLD) + ' s.'
        )

        if self.bench_mode:
            self.get_logger().warn(
                'BENCH MODE ON: obstacle braking is disabled and speed is capped at '
                + str(self.BENCH_SPEED) + ' m/s. Wheels must be off the ground.'
            )

    def publish_command(self, speed: float, steering: float) -> None:
        """Publish one final Ackermann command on ``drive``.

        Args:
            speed: Final speed in metres per second.
            steering: Final steering angle in radians.

        Returns:
            None.

        Side Effects:
            Publishes an ``AckermannDriveStamped`` message.
        """

        msg = AckermannDriveStamped()

        msg.header.stamp = self.get_clock().now().to_msg()

        msg.drive.speed = float(speed)
        msg.drive.steering_angle = float(steering)

        self.drive_publisher.publish(msg)

    def publish_stop(self) -> None:
        """Publish a zero-speed, zero-steering command.

        Returns:
            None.

        Side Effects:
            Publishes an ``AckermannDriveStamped`` stop command.
        """

        self.publish_command(0.0, 0.0)

    def hold_brake(self, reason: str, details: str = '') -> None:
        """Activate emergency braking and reset recovery progress.

        Args:
            reason: Short category identifying why braking is required.
            details: Human-readable diagnostic information.

        Returns:
            None.

        Side Effects:
            Publishes a stop, resets safe-scan recovery, and may log a warning.
        """

        self.brake_active = True
        self.safe_scans = 0

        self.publish_stop()

        now = time.monotonic()

        if (
            self.last_stop_reason is None
            or now - self.last_warning_time >= self.WARNING_INTERVAL
        ):
            self.get_logger().warn(
                f'STOP [{reason}]: {details}'
            )

            self.last_warning_time = now

        self.last_stop_reason = reason

    def must_stay_stopped(self) -> Optional[tuple[str, str]]:
        """Check the conditions that keep the car stopped no matter what.

        Returns:
            (reason, details) if the car must stay stopped, otherwise None.
        """

        if self.race_finished:
            return 'FINISHED', 'Target laps reached'

        waited = time.monotonic() - self.start_time

        if waited < self.STARTUP_HOLD:
            return 'STARTUP', 'Waiting for the lap counter to capture the start view'

        return None

    def sensor_problem(self) -> Optional[str]:
        """Check whether all required input messages are present and recent.

        The camera is required only when safety_source is 'camera'
        (otherwise the car could drive with no safety sensor at all).
        In 'fused' mode a missing camera just means LiDAR only.

        Returns:
            A problem description when an input is missing or stale, otherwise
            ``None``.

        Side Effects:
            None.
        """

        now = time.monotonic()

        timestamps = {
            'LiDAR': self.last_scan_time,
            'Odometry': self.last_odom_time,
            'Navigation': self.last_nav_time
        }

        if self.safety_source == 'camera':
            timestamps['Camera'] = self.last_vision_time

        for name, timestamp in timestamps.items():

            if timestamp is None:
                return f'Waiting for {name}'

            if now - timestamp > self.SENSOR_TIMEOUT:
                return f'{name} timeout'

        return None

    def fuse_vision(
        self,
        angles: np.ndarray,
        ranges: np.ndarray,
    ) -> np.ndarray:
        """Merge the camera's virtual scan into the range array (closest reading wins).

        Args:
            angles: Bearing of every LiDAR beam in radians.
            ranges: Mutable range array (changed in place).

        Returns:
            Boolean mask, True where the reading now comes from the camera.

        Side Effects:
            Replaces readings with closer camera readings.
        """

        from_camera = np.zeros(len(ranges), dtype=bool)

        if (
            self.safety_source == 'lidar'
            or self.vision_scan is None
            or self.last_vision_time is None
        ):
            return from_camera

        if time.monotonic() - self.last_vision_time > self.VISION_TIMEOUT:
            self.get_logger().warn(
                'Camera scan is stale; using LiDAR only',
                throttle_duration_sec=5.0
            )
            return from_camera

        vision = self.vision_scan
        vision_ranges = np.asarray(vision.ranges, dtype=float)

        if len(vision_ranges) == 0 or vision.angle_increment <= 0.0:
            return from_camera

        # LiDAR beams that fall inside the camera's field of view
        in_view = np.flatnonzero(
            (angles >= vision.angle_min) & (angles <= vision.angle_max)
        )

        if len(in_view) == 0:
            return from_camera

        # Matching camera beam for each of those LiDAR beams
        vision_index = np.round(
            (angles[in_view] - vision.angle_min) / vision.angle_increment
        ).astype(int)
        vision_index = np.clip(vision_index, 0, len(vision_ranges) - 1)

        camera = vision_ranges[vision_index]
        current = ranges[in_view]

        # Use the camera reading where it saw something and it is closer
        # (or the current reading is invalid or open space)
        closer = (
            np.isfinite(camera)
            & (camera > 0.0)
            & (~np.isfinite(current) | (current <= 0.0) | (camera < current))
        )

        ranges[in_view[closer]] = camera[closer]
        from_camera[in_view[closer]] = True

        return from_camera

    def calculate_ttc(
        self,
        speed: float,
    ) -> tuple[
        Optional[float],
        Optional[float],
        Optional[float],
        str,
        str,
        str,
        Optional[str],
    ]:
        """Calculate minimum TTC in three forward regions.

        Uses LiDAR, camera, or both depending on safety_source.

        Args:
            speed: Forward speed used to project closing speed in metres per
                second.

        Returns:
            Front, middle, and far TTC values; their triggering-beam details;
            and an optional scan problem. TTC values are ``None`` when scan
            geometry is unavailable or invalid.

        Side Effects:
            None.
        """

        scan = self.scan

        if scan is None or len(scan.ranges) == 0:
            return None, None, None, '', '', '', 'Missing LiDAR scan'

        metadata = (
            scan.angle_min,
            scan.angle_increment,
            scan.range_min,
            scan.range_max
        )

        if (
            not np.all(np.isfinite(metadata))
            or scan.angle_increment <= 0.0
            or scan.range_min < 0.0
            or scan.range_max <= scan.range_min
        ):
            return None, None, None, '', '', '', 'Invalid LiDAR geometry'

        angles = (
            scan.angle_min
            + np.arange(len(scan.ranges))
            * scan.angle_increment
        )

        ranges = np.asarray(
            scan.ranges,
            dtype=float
        ).copy()

        # Camera-only safety: start from "nothing seen" so only the camera counts.
        # (The LiDAR scan is still used for its angle layout.)
        if self.safety_source == 'camera':
            ranges[:] = np.inf

        # Merge in the camera (closest reading wins in each direction)
        from_camera = self.fuse_vision(angles, ranges)

        # Valid obstacle measurements
        hits = (
            np.isfinite(ranges)
            & (ranges >= scan.range_min)
            & (ranges <= scan.range_max)
            & (ranges > 0.0)
        )

        # +inf represents an open LiDAR return.
        observed = hits | np.isposinf(ranges)

        abs_angles = np.abs(angles)

        front_region = (
            abs_angles <= self.FRONT_HALF_ANGLE
        )

        middle_region = (
            (abs_angles > self.FRONT_HALF_ANGLE)
            & (abs_angles <= self.MIDDLE_MAX_ANGLE)
        )

        far_region = (
            (abs_angles > self.MIDDLE_MAX_ANGLE)
            & (abs_angles <= self.MAX_TTC_ANGLE)
        )

        # Closing speed toward each obstacle.
        closing_speed = speed * np.cos(angles)

        relevant = (
            hits
            & (abs_angles <= self.MAX_TTC_ANGLE)
            & (closing_speed > self.MIN_CLOSING_SPEED)
        )

        ttc = np.full(
            len(ranges),
            np.inf,
            dtype=float
        )

        ttc[relevant] = (
            ranges[relevant]
            / closing_speed[relevant]
        )

        def source_of(index: int) -> str:
            """Say which sensor a beam's reading came from."""

            if from_camera[index]:
                return 'camera'

            return 'lidar'

        def minimum_ttc(region: np.ndarray) -> tuple[float, str]:
            """Find the minimum TTC and triggering beam in one region.

            Args:
                region: Boolean mask selecting beams for the zone.

            Returns:
                Minimum TTC and a description of its beam. A region without a
                relevant obstacle returns infinite TTC.

            Side Effects:
                None.
            """

            indices = np.flatnonzero(
                region & relevant
            )

            if len(indices) == 0:
                return np.inf, 'No detected obstacle'

            index = int(
                indices[np.argmin(ttc[indices])]
            )

            return (
                float(ttc[index]),
                f'range={ranges[index]:.2f}m, '
                f'angle={np.degrees(angles[index]):+.1f}deg'
                + ', source=' + source_of(index)
            )

        front_ttc, front_details = minimum_ttc(
            front_region
        )

        middle_ttc, middle_details = minimum_ttc(
            middle_region
        )

        far_ttc, far_details = minimum_ttc(
            far_region
        )

        # Additional close-distance check directly ahead.
        front_hits = np.flatnonzero(
            hits & front_region
        )

        if len(front_hits) > 0:

            closest = int(
                front_hits[
                    np.argmin(ranges[front_hits])
                ]
            )

            if (
                ranges[closest]
                <= self.FRONT_STOP_DISTANCE
            ):
                front_ttc = 0.0

                front_details = (
                    f'Close front obstacle: '
                    f'range={ranges[closest]:.2f}m, '
                    f'angle={np.degrees(angles[closest]):+.1f}deg'
                    + ', source=' + source_of(closest)
                )

        return (
            front_ttc,
            middle_ttc,
            far_ttc,
            front_details,
            middle_details,
            far_details,
            None
        )

    def reduced_speed(
        self,
        requested_speed: float,
        front_ttc: float,
        middle_ttc: float,
        far_ttc: float,
    ) -> float:
        """Reduce speed according to the most restrictive TTC region.

        Args:
            requested_speed: Navigation speed request in metres per second.
            front_ttc: Front TTC evaluated at requested_speed, in seconds.
            middle_ttc: Middle TTC evaluated at requested_speed, in seconds.
            far_ttc: Far TTC evaluated at requested_speed, in seconds.

        Returns:
            Speed limited between the requested speed and configured moving
            speed floor.

        Side Effects:
            None.
        """

        
        speed_limit = min(
            requested_speed,
            requested_speed * front_ttc / self.TTC_FRONT_SLOW,
            requested_speed * middle_ttc / self.TTC_MIDDLE_SLOW,
            requested_speed * far_ttc / self.TTC_FAR_SLOW,
        )
        return min(
            requested_speed,
            max(self.MIN_MOVING_SPEED, speed_limit),
        )

    def evaluate_safety(self, new_scan: bool = False) -> None:
        """Evaluate cached inputs and publish the safe final command.

        Args:
            new_scan: Whether this evaluation was triggered by a new LiDAR scan
                that can advance recovery.

        Returns:
            None.

        Side Effects:
            Publishes a stopped or moving command and updates brake recovery
            state.
        """

        # Race finished or still in the startup hold: stay stopped, no recovery
        stay_stopped = self.must_stay_stopped()

        if stay_stopped is not None:
            self.hold_brake(stay_stopped[0], stay_stopped[1])
            return

        problem = self.sensor_problem()

        if problem is not None:
            self.hold_brake('INPUT', problem)
            return

        requested_speed = float(
            self.nav.drive.speed
        )

        requested_steering = float(
            self.nav.drive.steering_angle
        )

        if (
            not np.isfinite(requested_speed)
            or not np.isfinite(requested_steering)
            or not np.isfinite(self.measured_speed)
        ):
            self.hold_brake(
                'INPUT',
                'Invalid speed or steering'
            )
            return

        if requested_speed <= 0.0:
            self.hold_brake(
                'NAV',
                'Navigation requested zero speed'
            )
            return

        steering = float(
            np.clip(
                requested_steering,
                -self.MAX_STEERING,
                self.MAX_STEERING
            )
        )

        # First find a lower command using TTC at the navigation request.
        requested_result = self.calculate_ttc(requested_speed)
        if requested_result[-1] is not None:
            self.hold_brake('SCAN', requested_result[-1])
            return

        safe_speed = self.reduced_speed(
            requested_speed,
            *requested_result[:3],
        )

       
        evaluation_speed = max(abs(self.measured_speed), safe_speed)

        (
            front_ttc,
            middle_ttc,
            far_ttc,
            front_details,
            middle_details,
            far_details,
            problem
        ) = self.calculate_ttc(evaluation_speed)

        if problem is not None:
            self.hold_brake('SCAN', problem)
            return

        # Which emergency stop (if any) applies right now
        would_stop = None

        if front_ttc <= self.TTC_FRONT_STOP:
            would_stop = ('FRONT', f'TTC={front_ttc:.2f}s; {front_details}')
        elif middle_ttc <= self.TTC_MIDDLE_STOP:
            would_stop = ('MIDDLE', f'TTC={middle_ttc:.2f}s; {middle_details}')
        elif far_ttc <= self.TTC_FAR_STOP:
            would_stop = ('FAR', f'TTC={far_ttc:.2f}s; {far_details}')

        # Bench mode: log the stop instead of braking, drive slowly, no recovery logic
        if self.bench_mode:

            if would_stop is not None:
                self.get_logger().warn(
                    'BENCH MODE (not braking): would STOP [' + would_stop[0] + ']: '
                    + would_stop[1],
                    throttle_duration_sec=1.0
                )

            self.brake_active = False
            self.safe_scans = 0
            self.publish_command(
                min(safe_speed, self.BENCH_SPEED),
                steering
            )
            return

        # Emergency braking
        if would_stop is not None:
            self.hold_brake(would_stop[0], would_stop[1])
            return

        # Automatic recovery.
        if self.brake_active:

            safe_to_recover = (
                front_ttc >= self.TTC_FRONT_RECOVER
                and middle_ttc >= self.TTC_MIDDLE_RECOVER
                and far_ttc >= self.TTC_FAR_RECOVER
            )

            if not safe_to_recover:

                self.safe_scans = 0
                self.publish_stop()
                return

            if new_scan:
                self.safe_scans += 1

            if (
                self.safe_scans
                < self.SAFE_SCANS_TO_RELEASE
            ):
                self.publish_stop()
                return

            self.brake_active = False
            self.safe_scans = 0
            self.last_stop_reason = None

            self.get_logger().info(
                'RECOVERED: 5 consecutive safe scans'
            )

        self.publish_command(
            safe_speed,
            steering
        )

    def scan_callback(self, msg: LaserScan) -> None:
        """Store and evaluate one new LiDAR scan.

        Args:
            msg: Current LiDAR scan.

        Returns:
            None.

        Side Effects:
            Updates scan state and publishes a safety-gated command.
        """

        self.scan = msg
        self.last_scan_time = time.monotonic()

        self.evaluate_safety(
            new_scan=True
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

    def race_finished_callback(self, msg: Bool) -> None:
        """Stop the car for good once the lap counter says the race is over.

        Args:
            msg: True when the target number of laps is reached.

        Returns:
            None.
        """

        if msg.data and not self.race_finished:
            self.race_finished = True
            self.get_logger().info('Race finished signal received. Stopping the car.')
            self.hold_brake('FINISHED', 'Target laps reached')

    def odom_callback(self, msg: Odometry) -> None:
        """Store measured longitudinal speed from odometry.

        Args:
            msg: Current vehicle odometry.

        Returns:
            None.

        Side Effects:
            Updates speed state and may activate braking for invalid input.
        """

        self.measured_speed = float(
            msg.twist.twist.linear.x
        )

        self.last_odom_time = time.monotonic()

        if not np.isfinite(self.measured_speed):
            self.hold_brake(
                'ODOM',
                'Invalid measured speed'
            )

    def nav_callback(self, msg: AckermannDriveStamped) -> None:
        """Store and evaluate the latest navigation command.

        Args:
            msg: Requested speed and steering from navigation.

        Returns:
            None.

        Side Effects:
            Updates navigation state, may reset recovery, and publishes a
            safety-gated command.
        """

        if (
            self.brake_active
            and self.nav is not None
        ):
            old_speed = float(
                self.nav.drive.speed
            )

            old_steering = float(
                self.nav.drive.steering_angle
            )

            if (
                abs(
                    msg.drive.speed - old_speed
                ) > 0.3
                or abs(
                    msg.drive.steering_angle
                    - old_steering
                ) > np.radians(10.0)
            ):
                self.safe_scans = 0

        self.nav = msg
        self.last_nav_time = time.monotonic()

        self.evaluate_safety(
            new_scan=False
        )

    def watchdog(self) -> None:
        """Hold the brake while required inputs are stale or recovery is active.

        Returns:
            None.

        Side Effects:
            May publish a stop command and warning.
        """

        if self.bench_mode:
            self.get_logger().warn(
                'BENCH MODE ON: obstacle braking disabled. Wheels must be off the ground.',
                throttle_duration_sec=5.0
            )

        stay_stopped = self.must_stay_stopped()

        if stay_stopped is not None:
            self.hold_brake(stay_stopped[0], stay_stopped[1])
            return

        problem = self.sensor_problem()

        if problem is not None:
            self.hold_brake(
                'WATCHDOG',
                problem
            )

        elif self.brake_active:
            self.publish_stop()


def main(args: Optional[list[str]] = None) -> None:
    """Run the three-stage safety node and stop the car before shutdown.

    Args:
        args: Optional ROS command-line arguments.

    Returns:
        None.

    Side Effects:
        Initializes ROS, spins ``SafetyNode3Stage``, publishes repeated stop
        commands on exit, and shuts ROS down.
    """

    rclpy.init(
        args=args,
        signal_handler_options=SignalHandlerOptions.NO
    )

    node = SafetyNode3Stage()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        node.get_logger().info(
            'Ctrl+C received. Stopping car.'
        )

    finally:
        if rclpy.ok():

            for _ in range(5):
                node.publish_stop()
                time.sleep(0.05)

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
