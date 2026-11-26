# Milestone 4: Camera–LiDAR Reactive Driving

This ROS 2 Python package provides two reactive driving configurations for an F1TENTH car. `milestone4_py.py` combines a RealSense camera and LiDAR for gap following, lap counting, and autonomous emergency braking (AEB). `milestone4_lidar_py.py` uses LiDAR-only disparity navigation with dynamic TTC safety. In both configurations, navigation requests a command on `/nav`, and the safety node publishes the final command on `/drive`.

## System diagrams

### Camera–LiDAR fusion: `milestone4_py.py`

```mermaid
flowchart LR
    RGB[RealSense RGB image] --> V[vision_node]
    DEPTH[RealSense depth image] --> V
    CINFO[Camera info] --> V
    V -->|vision/scan: LaserScan| G[gap_follow_node]
    V -->|vision/scan: LaserScan| S[safety_node]
    V -->|vision/debug_image| DEBUG[Debug display]
    LIDAR[LiDAR /scan] --> G
    LIDAR --> S
    G -->|/nav: AckermannDriveStamped| S
    ODOM[Odometry /odom] --> S
    RGB --> L[lap_counter_node]
    L -->|/race_finished: Bool| S
    S -->|/drive: AckermannDriveStamped| CAR[F1TENTH drive interface]
```

### LiDAR-only navigation: `milestone4_lidar_py.py`

```mermaid
flowchart LR
    LIDAR[LiDAR /scan] --> N[disparity_navigation_improved]
    LIDAR --> S[dynamic_safety]
    N -->|/nav: AckermannDriveStamped| S
    ODOM[Odometry /odom] --> S
    S -->|/drive: AckermannDriveStamped| CAR[F1TENTH drive interface]
```

The topics used across these configurations are:

| Topic | Type | Role |
| --- | --- | --- |
| `/scan` | `sensor_msgs/msg/LaserScan` | LiDAR input to navigation and safety |
| `/camera/camera/color/image_raw` | `sensor_msgs/msg/Image` | Color input to perception and lap counting |
| `/camera/camera/depth/image_rect_raw` | `sensor_msgs/msg/Image` | Depth input to perception |
| `/camera/camera/color/camera_info`, `/camera/camera/depth/camera_info` | `sensor_msgs/msg/CameraInfo` | Camera intrinsics for obstacle bearings and range estimates |
| `vision/scan` | `sensor_msgs/msg/LaserScan` | Camera-derived virtual scan |
| `vision/debug_image` | `sensor_msgs/msg/Image` | Floor-mask visualization for tuning |
| `/nav` | `ackermann_msgs/msg/AckermannDriveStamped` | Requested speed and steering |
| `/odom` | `nav_msgs/msg/Odometry` | Measured vehicle speed for TTC evaluation |
| `/race_finished` | `std_msgs/msg/Bool` | Latches a stop after the target lap count |
| `/drive` | `ackermann_msgs/msg/AckermannDriveStamped` | Final command from the safety node |

Relative topic names such as `vision/scan`, `nav`, and `drive` resolve to root-level topics when the launch file is run without a namespace. The camera driver and LiDAR driver are separate from this package and must publish their respective inputs.

## Algorithms

### LiDAR-only disparity navigation

`disparity_navigation_improved.py` uses `/scan` without camera input. It extends the nearer side of each large depth change to account for half the 0.35 m car width plus a 0.13 m safety margin. It then considers usable directions within 90° of straight ahead. For target selection, readings at or beyond 2.0 m are equally good: the node chooses a qualifying beam nearest the middle of their angular span. If no reading reaches 2.0 m, it chooses from the farthest readings, preferring the previous target when it remains a candidate. The 2.0 m value affects target selection; it does not discard longer LiDAR readings.

The node limits requested steering to ±20° and checks side readings from 90° to 135°. If a nearby wall is on the side it is turning toward, it cancels that turn; a turn away from the wall remains allowed. With a usable target, it requests 2.0 m/s on `/nav`, which `dynamic_safety.py` may reduce or stop. Invalid or stale LiDAR scans and scans without a usable target produce a zero-speed request.

### AEB and final command

In the main camera–LiDAR launch, `safety_node.py` is the final command gate. By default, it compares LiDAR and fresh camera readings at matching bearings and uses the closer valid obstacle distance. The `safety_source` launch argument also permits `lidar` or `camera` for controlled comparisons. Even in `camera` mode, the implementation requires a LiDAR scan for angular geometry and input monitoring.

The separate LiDAR-only launch, `milestone4_lidar_py.py`, runs `dynamic_safety.py`. It estimates time to collision (TTC) using the requested steering direction and checks two regions centered on that direction:

| Zone | Bearing relative to requested steering | Stop TTC | Slow TTC | Recovery TTC |
| --- | --- | ---: | ---: | ---: |
| Front | 0–5° | 0.8 s | 1.5 s | 1.0 s |
| Middle | 5–35° | 0.5 s | 1.0 s | 0.7 s |

`dynamic_safety.py` reduces the requested speed as TTC approaches a slow threshold, with a configured moving-speed floor of 0.7 m/s; an emergency condition produces a zero-speed command. An obstacle within 0.15 m directly ahead also triggers a stop. It evaluates both the requested and measured speeds and requires five consecutive safe LiDAR scans to recover after braking.

The main launch's `safety_node.py` has its own TTC checks and keeps the car stopped for the first 3 s to allow the lap counter to capture its start view. It also stops for missing or stale required LiDAR, odometry, or navigation input (0.5 s timeout); camera input is additionally required in `camera` mode. In default `fused` mode, stale camera data is omitted and LiDAR remains the safety input. A completed race remains stopped. Each launch should have only its own safety node publishing to `/drive`.

### Camera perception

`vision_node.py` converts color and depth images into a 160-beam virtual `LaserScan` at a nominal 15 Hz. It uses camera intrinsics and a configured camera height of 0.25 m to estimate bearings and distances.

The color path downsamples and blurs the image, thresholds bright floor pixels in HSV, removes strong edges, and cleans the mask with morphology. For each image column, the lowest non-floor pixel is treated as a possible obstacle-to-floor contact point; floor-plane geometry converts that pixel to a range. The depth path samples the image, rejects points near the floor or too high above the camera, and requires at least three obstacle pixels in a column before selecting a range. Fresh color and depth estimates are mapped to angular beams; the nearer valid estimate wins. Estimates older than 0.3 s are omitted. An unavailable estimate is left as infinity, meaning no obstacle was detected in that beam.

### Gap following and sensor fusion

`gap_follow_node.py` consumes LiDAR scans and the latest camera virtual scan. It maps camera bearings onto LiDAR beams and uses a valid camera distance when it is closer than the LiDAR reading. Camera data older than 0.5 s is ignored, leaving LiDAR-based navigation available. The merged scan is processed with disparity extension to pad obstacle edges for vehicle width and a safety margin. The node selects a target in the forward field of view, limits steering, and checks side-wall distance before publishing `/nav`. With the current configuration, a blocked turn on the nearby side is cancelled. Missing, invalid, stale, or unusable LiDAR data leads to a zero-speed navigation request.

### Lap counting

`lap_counter_node.py` uses ORB feature matching and geometric verification on RGB images to recognize a return to the starting view. It waits 30 frames before capturing that reference, requires the view to be left and then confirmed again across multiple frames, and enforces a minimum 5 s between counts. The main launch file sets `target_laps` to 3. Once that count is reached, it publishes `True` on `/race_finished`; the safety node then holds a permanent stop.

## Improvements over Milestone 2

The LiDAR configuration in `milestone4_lidar_py.py` builds on the submitted Milestone 2 `gap_follow_node.py` and `safety_node.py`:

- **More clearance when selecting a path:** Milestone 2 already extended LiDAR disparities by half the car width. `disparity_navigation_improved.py` adds a 0.13 m safety margin to that width and checks the nearby side wall before completing a turn. The intended improvement is to reduce routes that fit the vehicle on paper but leave too little room around a wall or static obstacle.
- **Earlier speed reduction and recoverable AEB:** Milestone 2's safety node used one 0.5 s TTC stop threshold and latched its brake until restart. `dynamic_safety.py` uses steering-centered front and middle regions, slows as TTC falls, and releases an emergency stop only after five consecutive safe scans. The intended improvement is to respond to hazards before a hard stop while allowing driving to resume after the path clears.
- **Higher average speed:** In track testing, the car's average speed was higher than Milestone 2's 0.8 m/s maximum. The current `disparity_navigation_improved.py` requests 2.0 m/s when it has a usable target, while `dynamic_safety.py` can limit or stop that command.

## Improvements over Milestone 3

The main `milestone4_py.py` configuration addresses limits of Milestone 3's camera-based navigation and safety:

- **Obstacle estimates beyond one depth strip:** Milestone 3's `vision_node.py` averaged a ten-row band of the depth image. Milestone 4's `vision_node.py` also locates floor boundaries in color images and searches above the floor in the depth image. The intended improvement is to detect walls and obstacles that the narrow strip may miss, while using the closer valid estimate at each bearing.
- **A second sensor for route decisions:** Milestone 3's vision `gap_follow_node.py` selected a path from the camera depth profile alone. Milestone 4's `gap_follow_node.py` merges fresh camera ranges with LiDAR before planning and uses LiDAR when the camera scan is stale. This is intended to reduce blind spots from the camera's narrower field of view and to keep navigation responsive to obstacles seen by either sensor.
- **Braking based on approach speed and direction:** Milestone 3's vision `safety_node.py` stopped when a central depth region fell below a fixed 0.7 m threshold. Milestone 4's `safety_node.py` checks TTC using vehicle speed and fused ranges. The intended improvement is to slow earlier for an approaching obstacle while avoiding the same response to every obstacle distance and bearing.
- **Lap completion remains connected to braking:** The visual lap counter still publishes `/race_finished`, and the Milestone 4 safety node holds the final stop after the target lap count.

## Testing observations

We first tested the navigation approach in the F1TENTH simulator before moving to the real vehicle.

Track tests of the LiDAR disparity navigation led to these tuning decisions:

- **Too close to the right wall:** The car repeatedly approached the right wall until safety intervened. Adding a preference for the center alone did not resolve it. Limiting the target-selection distance to 2.0 m and choosing a beam near the middle when multiple valid readings reached 2.0 m resolved the behavior in those tests.
- **Too close to the wall on curves:** The car left too little clearance while turning. Increasing the disparity extension safety margin to its current value of 0.13 m improved clearance on the tested curves.
- **Side steering correction:** We tested steering away from nearby side walls to address both the right-wall approach and close turns. We later left this correction disabled because it could introduce unwanted steering errors.
- **Target tolerance:** We tried allowing nearly equal target distances to reduce unwanted steering changes between similarly good angles. We later set `target_tolerance` to 0.0 because the tolerance contributed to the wall-distance issues.

## Demo Notes

- Our pure LiDAR implementation only takes the most recent readings from the LiDAR scan and stops if there is stale or invalid readings or if it doesn't receive anything from the LiDAR.
- The gap follow node combines camera and LiDAR readings, uses the closer valid obstacle reading, and continues with LiDAR when camera data is stale.
- Compared with Milestone 2, the car now moves more smoothly without the same steering wiggle. In track testing, its average speed was higher than Milestone 2's 0.8 m/s maximum. The LiDAR safety node now adjusts speed dynamically and checks separate front and middle TTC regions.


