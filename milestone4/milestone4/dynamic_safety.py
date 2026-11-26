"""Gate LiDAR navigation commands with steering-centered two-zone TTC safety checks.

The node subscribes to ``scan``, ``nav``, and vehicle odometry, then publishes
the final command on ``drive``. Steering-centered front and middle angular zones use
different TTC thresholds for braking, speed reduction, and recovery.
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
from ackermann_msgs.msg import AckermannDriveStamped


SCAN_QOS = QoSProfile(
    depth=1,
    reliability=ReliabilityPolicy.BEST_EFFORT
)


class DynamicSafetyNode(Node):
    """Apply steering-centered two-zone TTC braking to navigation commands.

    The narrow front zone is strictest, while the surrounding middle zone uses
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

    # LiDAR observation regions
    FRONT_HALF_ANGLE = np.radians(5.0)
    MIDDLE_MAX_ANGLE = np.radians(35.0)

    # Steering-based speed limits
    FAST_STEERING_ANGLE = np.radians(10.0)
    SLOW_STEERING_ANGLE = np.radians(15.0)

    # Immediate front protection
    FRONT_STOP_DISTANCE = 0.15

    # Vehicle settings
    MAX_STEERING = np.radians(20.0)
    MIN_MOVING_SPEED = 0.7
    MIN_CLOSING_SPEED = 0.05

    # Recovery and sensor monitoring
    SAFE_SCANS_TO_RELEASE = 5
    SENSOR_TIMEOUT = 0.5

    # Logging
    WARNING_INTERVAL = 10.0

    def __init__(self) -> None:
        """Create ROS interfaces and initialize two-zone dynamic safety state.

        Returns:
            None.

        Side Effects:
            Creates the drive publisher, input subscriptions, and watchdog
            timer, then logs that the safety node has started.
        """
        super().__init__('dynamic_safety')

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
            'odom',
            self.odom_callback,
            SCAN_QOS
        )

        self.nav_subscription = self.create_subscription(
            AckermannDriveStamped,
            'nav',
            self.nav_callback,
            10
        )

        # Cache the latest inputs required for each safety evaluation.
        self.scan: Optional[LaserScan] = None
        self.nav: Optional[AckermannDriveStamped] = None
        self.measured_speed: float = 0.0

        self.last_scan_time: Optional[float] = None
        self.last_odom_time: Optional[float] = None
        self.last_nav_time: Optional[float] = None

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
            'Steering-centered two-zone dynamic safety started.'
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

    def sensor_problem(self) -> Optional[str]:
        """Check whether all required input messages are present and recent.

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

        for name, timestamp in timestamps.items():

            if timestamp is None:
                return f'Waiting for {name}'

            if now - timestamp > self.SENSOR_TIMEOUT:
                return f'{name} timeout'

        return None

    def calculate_ttc(
        self,
        speed: float,
        steering: float,
    ) -> tuple[
        Optional[float],
        Optional[float],
        str,
        str,
        Optional[str],
    ]:
        """Calculate TTC relative to steering, with fixed front-distance protection.

        Args:
            speed: Forward speed used to project closing speed in metres per
                second.
            steering: Clamped requested steering angle in radians. This shifts
                both TTC zones and the projected closing-speed direction; it
                approximates a heading, not a curved vehicle trajectory.

        Returns:
            Front and middle TTC values; their triggering-beam details;
            and an optional scan problem. TTC values are ``None`` when scan
            geometry is unavailable or invalid.

        Side Effects:
            None.
        """

        scan = self.scan

        if scan is None or len(scan.ranges) == 0:
            return None, None, '', '', 'Missing LiDAR scan'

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
            return None, None, '', '', 'Invalid LiDAR geometry'

        angles = (
            scan.angle_min
            + np.arange(len(scan.ranges))
            * scan.angle_increment
        )

        ranges = np.asarray(
            scan.ranges,
            dtype=float
        )

        # Valid obstacle measurements
        hits = (
            np.isfinite(ranges)
            & (ranges >= scan.range_min)
            & (ranges <= scan.range_max)
            & (ranges > 0.0)
        )

        # Wrap relative bearings so the windows follow the requested steering.
        relative_angles = np.arctan2(
            np.sin(angles - steering),
            np.cos(angles - steering),
        )
        abs_relative = np.abs(relative_angles)
        front_region = abs_relative <= self.FRONT_HALF_ANGLE
        middle_region = (
            (abs_relative > self.FRONT_HALF_ANGLE)
            & (abs_relative <= self.MIDDLE_MAX_ANGLE)
        )
        closing_speed = speed * np.cos(relative_angles)
        relevant = (
            hits
            & (abs_relative <= self.MIDDLE_MAX_ANGLE)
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

        def minimum_ttc(region: np.ndarray) -> tuple[float, str]:
            """Find the minimum TTC and triggering beam in one region.

            Args:
                region: Boolean mask selecting LiDAR beams for the zone.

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
            )

        front_ttc, front_details = minimum_ttc(
            front_region
        )

        middle_ttc, middle_details = minimum_ttc(
            middle_region
        )

        # Additional close-distance check directly ahead.
        front_hits = np.flatnonzero(
            hits & (np.abs(np.arctan2(np.sin(angles), np.cos(angles)))
                    <= self.FRONT_HALF_ANGLE)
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
                )

        return (
            front_ttc,
            middle_ttc,
            front_details,
            middle_details,
            None
        )

    def reduced_speed(
        self,
        requested_speed: float,
        front_ttc: float,
        middle_ttc: float,
    ) -> float:
        """Reduce speed according to the most restrictive TTC region.

        Args:
            requested_speed: Navigation speed request in metres per second.
            front_ttc: Front TTC evaluated at requested_speed, in seconds.
            middle_ttc: Middle TTC evaluated at requested_speed, in seconds.

        Returns:
            Speed limited between the requested speed and configured moving
            speed floor.

        Side Effects:
            None.
        """

        # TTC is inversely proportional to speed. Cap the request so each
        # zone aims for its SLOW threshold, then enforce the moving floor.
        speed_limit = min(
            requested_speed,
            requested_speed * front_ttc / self.TTC_FRONT_SLOW,
            requested_speed * middle_ttc / self.TTC_MIDDLE_SLOW,
        )
        return min(
            requested_speed,
            max(self.MIN_MOVING_SPEED, speed_limit),
        )

    def steering_limited_speed(
        self,
        requested_speed: float,
        steering: float,
    ) -> float:
        """Limit speed from steering demand.

        Args:
            requested_speed: Navigation speed request in metres per second.
            steering: Final steering angle in radians.

        Returns:
            Requested speed up to 10 degrees, a linear reduction to the moving
            speed floor at 15 degrees, and the floor above 15 degrees.

        Side Effects:
            None.
        """

        steering_speed = float(
            np.interp(
                abs(steering),
                [self.FAST_STEERING_ANGLE, self.SLOW_STEERING_ANGLE],
                [requested_speed, self.MIN_MOVING_SPEED],
            )
        )
        return min(
            requested_speed,
            max(self.MIN_MOVING_SPEED, steering_speed),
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
        requested_result = self.calculate_ttc(requested_speed, steering)
        if requested_result[-1] is not None:
            self.hold_brake('SCAN', requested_result[-1])
            return

        safe_speed = self.reduced_speed(
            requested_speed,
            *requested_result[:2],
        )
        safe_speed = min(
            safe_speed,
            self.steering_limited_speed(requested_speed, steering),
        )

        # Recheck the proposed speed before allowing motion. Actual motion
        # still takes priority: a lower command is not instant deceleration.
        evaluation_speed = max(abs(self.measured_speed), safe_speed)

        (
            front_ttc,
            middle_ttc,
            front_details,
            middle_details,
            problem
        ) = self.calculate_ttc(evaluation_speed, steering)

        if problem is not None:
            self.hold_brake('SCAN', problem)
            return

        # Emergency braking: narrow front region.
        if front_ttc <= self.TTC_FRONT_STOP:

            self.hold_brake(
                'FRONT',
                f'TTC={front_ttc:.2f}s; {front_details}'
            )
            return

        # Emergency braking: middle-angle region.
        if middle_ttc <= self.TTC_MIDDLE_STOP:

            self.hold_brake(
                'MIDDLE',
                f'TTC={middle_ttc:.2f}s; {middle_details}'
            )
            return

        # Automatic recovery.
        if self.brake_active:

            safe_to_recover = (
                front_ttc >= self.TTC_FRONT_RECOVER
                and middle_ttc >= self.TTC_MIDDLE_RECOVER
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
                'RECOVERED: 5 consecutive safe LiDAR scans'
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

        problem = self.sensor_problem()

        if problem is not None:
            self.hold_brake(
                'WATCHDOG',
                problem
            )

        elif self.brake_active:
            self.publish_stop()


def main(args: Optional[list[str]] = None) -> None:
    """Run dynamic safety and stop the car before shutdown.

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

    node = DynamicSafetyNode()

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
