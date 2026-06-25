# Copyright 2025-2026 Dimensional Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import datetime
import difflib
import math
import threading
import time
from typing import Any

import cv2
import numpy as np
from reactivex.disposable import Disposable
from unitree_webrtc_connect.constants import RTC_TOPIC

from dimos.agents.annotation import skill
from dimos.core.core import rpc
from dimos.core.module import Module, ModuleConfig
from dimos.core.stream import In
from dimos.msgs.geometry_msgs.PoseStamped import PoseStamped
from dimos.msgs.geometry_msgs.Quaternion import Quaternion
from dimos.msgs.geometry_msgs.Twist import Twist
from dimos.msgs.geometry_msgs.Vector3 import Vector3
from dimos.msgs.sensor_msgs.CameraInfo import CameraInfo
from dimos.msgs.sensor_msgs.Image import Image
from dimos.navigation.base import NavigationState
from dimos.navigation.navigation_spec import NavigationInterfaceSpec
from dimos.robot.unitree.go2.connection_spec import GO2ConnectionSpec
from dimos.utils.logging_config import setup_logger

logger = setup_logger()


UNITREE_WEBRTC_CONTROLS: list[tuple[str, int, str]] = [
    # ("Damp", 1001, "Lowers the robot to the ground fully."),
    (
        "BalanceStand",
        1002,
        "Activates a mode that maintains the robot in a balanced standing position.",
    ),
    (
        "StandUp",
        1004,
        "Commands the robot to transition from a sitting or prone position to a standing posture.",
    ),
    (
        "StandDown",
        1005,
        "Instructs the robot to move from a standing position to a sitting or prone posture.",
    ),
    (
        "RecoveryStand",
        1006,
        "Recovers the robot to a state from which it can take more commands. Useful to run after multiple dynamic commands like front flips, Must run after skills like sit and jump and standup.",
    ),
    ("Sit", 1009, "Commands the robot to sit down from a standing or moving stance."),
    (
        "RiseSit",
        1010,
        "Commands the robot to rise back to a standing position from a sitting posture.",
    ),
    (
        "SwitchGait",
        1011,
        "Switches the robot's walking pattern or style dynamically, suitable for different terrains or speeds.",
    ),
    ("Trigger", 1012, "Triggers a specific action or custom routine programmed into the robot."),
    (
        "BodyHeight",
        1013,
        "Adjusts the height of the robot's body from the ground, useful for navigating various obstacles.",
    ),
    (
        "FootRaiseHeight",
        1014,
        "Controls how high the robot lifts its feet during movement, which can be adjusted for different surfaces.",
    ),
    (
        "SpeedLevel",
        1015,
        "Sets or adjusts the speed at which the robot moves, with various levels available for different operational needs.",
    ),
    (
        "Hello",
        1016,
        "Performs a greeting action, which could involve a wave or other friendly gesture.",
    ),
    ("Stretch", 1017, "Engages the robot in a stretching routine."),
    (
        "TrajectoryFollow",
        1018,
        "Directs the robot to follow a predefined trajectory, which could involve complex paths or maneuvers.",
    ),
    (
        "ContinuousGait",
        1019,
        "Enables a mode for continuous walking or running, ideal for long-distance travel.",
    ),
    ("Content", 1020, "To display or trigger when the robot is happy."),
    ("Wallow", 1021, "The robot falls onto its back and rolls around."),
    (
        "Dance1",
        1022,
        "Performs a predefined dance routine 1, programmed for entertainment or demonstration.",
    ),
    ("Dance2", 1023, "Performs another variant of a predefined dance routine 2."),
    ("GetBodyHeight", 1024, "Retrieves the current height of the robot's body from the ground."),
    (
        "GetFootRaiseHeight",
        1025,
        "Retrieves the current height at which the robot's feet are being raised during movement.",
    ),
    (
        "GetSpeedLevel",
        1026,
        "Retrieves the current speed level setting of the robot.",
    ),
    (
        "SwitchJoystick",
        1027,
        "Switches the robot's control mode to respond to joystick input for manual operation.",
    ),
    (
        "Pose",
        1028,
        "Commands the robot to assume a specific pose or posture as predefined in its programming.",
    ),
    ("Scrape", 1029, "The robot performs a scraping motion."),
    (
        "FrontFlip",
        1030,
        "Commands the robot to perform a front flip, showcasing its agility and dynamic movement capabilities.",
    ),
    (
        "FrontJump",
        1031,
        "Instructs the robot to jump forward, demonstrating its explosive movement capabilities.",
    ),
    (
        "FrontPounce",
        1032,
        "Commands the robot to perform a pouncing motion forward.",
    ),
    (
        "WiggleHips",
        1033,
        "The robot performs a hip wiggling motion, often used for entertainment or demonstration purposes.",
    ),
    (
        "GetState",
        1034,
        "Retrieves the current operational state of the robot, including its mode, position, and status.",
    ),
    (
        "EconomicGait",
        1035,
        "Engages a more energy-efficient walking or running mode to conserve battery life.",
    ),
    ("FingerHeart", 1036, "Performs a finger heart gesture while on its hind legs."),
    (
        "Handstand",
        1301,
        "Commands the robot to perform a handstand, demonstrating balance and control.",
    ),
    (
        "CrossStep",
        1302,
        "Commands the robot to perform cross-step movements.",
    ),
    (
        "OnesidedStep",
        1303,
        "Commands the robot to perform one-sided step movements.",
    ),
    ("Bound", 1304, "Commands the robot to perform bounding movements."),
    ("MoonWalk", 1305, "Commands the robot to perform a moonwalk motion."),
    ("LeftFlip", 1042, "Executes a flip towards the left side."),
    ("RightFlip", 1043, "Performs a flip towards the right side."),
    ("Backflip", 1044, "Executes a backflip, a complex and dynamic maneuver."),
]


_UNITREE_COMMANDS = {
    name: (id_, description)
    for name, id_, description in UNITREE_WEBRTC_CONTROLS
    if name not in ["Reverse", "Spin"]
}


class UnitreeSkillContainerConfig(ModuleConfig):
    camera_info: CameraInfo | None = None
    marker_size: float = 0.10  # ArUco marker physical size in meters (default 10cm)


class UnitreeSkillContainer(Module):
    """Container for Unitree Go2 robot skills using the new framework."""

    config: UnitreeSkillContainerConfig

    _navigation: NavigationInterfaceSpec
    _connection: GO2ConnectionSpec

    color_image: In[Image]

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._latest_image: Image | None = None
        self._image_lock = threading.Lock()

    @rpc
    def start(self) -> None:
        super().start()
        # Initialize TF early so it can start receiving transforms.
        _ = self.tf
        self.register_disposable(Disposable(self.color_image.subscribe(self._on_color_image)))

    @rpc
    def stop(self) -> None:
        super().stop()

    def _on_color_image(self, image: Image) -> None:
        with self._image_lock:
            self._latest_image = image

    @skill
    def relative_move(self, forward: float = 0.0, left: float = 0.0, degrees: float = 0.0) -> str:
        """Move the robot relative to its current position.

        The `degrees` arguments refers to the rotation the robot should be at the end, relative to its current rotation.

        Example calls:

            # Move to a point that's 2 meters forward and 1 to the right.
            relative_move(forward=2, left=-1, degrees=0)

            # Move back 1 meter, while still facing the same direction.
            relative_move(forward=-1, left=0, degrees=0)

            # Rotate 90 degrees to the right (in place)
            relative_move(forward=0, left=0, degrees=-90)

            # Move 3 meters left, and face that direction
            relative_move(forward=0, left=3, degrees=90)
        """
        forward, left, degrees = float(forward), float(left), float(degrees)

        tf = self.tf.get("world", "base_link")
        if tf is None:
            return "Failed to get the position of the robot."

        # TODO: Improve this. This is not a nice way to do it. I should
        # subscribe to arrival/cancellation events instead.

        self._navigation.set_goal(self._generate_new_goal(tf.to_pose(), forward, left, degrees))

        time.sleep(1.0)

        start_time = time.monotonic()
        timeout = 100.0
        while self._navigation.get_state() == NavigationState.FOLLOWING_PATH:
            if time.monotonic() - start_time > timeout:
                return "Navigation timed out"
            time.sleep(0.1)

        time.sleep(1.0)

        if not self._navigation.is_goal_reached():
            return "Navigation was cancelled or failed"
        else:
            return "Navigation goal reached"

    def _generate_new_goal(
        self, current_pose: PoseStamped, forward: float, left: float, degrees: float
    ) -> PoseStamped:
        local_offset = Vector3(forward, left, 0)
        global_offset = current_pose.orientation.rotate_vector(local_offset)
        goal_position = current_pose.position + global_offset

        current_euler = current_pose.orientation.to_euler()
        goal_yaw = current_euler.yaw + math.radians(degrees)
        goal_euler = Vector3(current_euler.roll, current_euler.pitch, goal_yaw)
        goal_orientation = Quaternion.from_euler(goal_euler)

        return PoseStamped(position=goal_position, orientation=goal_orientation)

    @skill
    def wait(self, seconds: float) -> str:
        """Wait for a specified amount of time.

        Args:
            seconds: Seconds to wait
        """
        time.sleep(seconds)
        return f"Wait completed with length={seconds}s"

    @skill
    def current_time(self) -> str:
        """Provides current time."""
        return str(datetime.datetime.now())

    @skill
    def rotate_to_yaw(self, target_degrees: float) -> str:
        """Rotate the robot to face a specific absolute heading in the map frame.

        Unlike relative_move which rotates relative to the current heading,
        this skill rotates to an absolute target heading regardless of where
        the robot is currently facing. Always takes the shortest rotation path.

        Args:
            target_degrees: Target heading in degrees in the map frame.
                0 = forward along map X axis, 90 = left, -90 = right, 180 = backward.

        Example usage:

            rotate_to_yaw(0)    # face forward along map X axis
            rotate_to_yaw(90)   # face left
            rotate_to_yaw(-90)  # face right
        """
        target_degrees = float(target_degrees)

        tf = self.tf.get("world", "base_link")
        if tf is None:
            return "Failed to get robot position."

        current_yaw_deg = math.degrees(tf.to_pose().orientation.to_euler().yaw)

        # Shortest path delta, normalized to [-180, 180]
        delta = (target_degrees - current_yaw_deg + 180) % 360 - 180

        logger.info(
            f"rotate_to_yaw: current={current_yaw_deg:.1f}° target={target_degrees:.1f}° delta={delta:.1f}°"
        )

        return self.relative_move(forward=0, left=0, degrees=delta)

    # ------------------------------------------------------------------
    # ArUco marker alignment
    # ------------------------------------------------------------------

    def _get_camera_matrices(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Return (K, D, new_K) for the configured camera, or None if no camera_info."""
        ci = self.config.camera_info
        if ci is None:
            return None
        K = ci.get_K_matrix()
        D = ci.get_D_coeffs().reshape(4, 1)  # fisheye expects (4,1)
        new_K = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
            K, D, (ci.width, ci.height), np.eye(3), balance=0.0
        )
        return K, D, new_K

    def _detect_aruco_pose(
        self, marker_id: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Detect an ArUco marker and return (rvec, tvec, undistorted_frame) or None."""
        with self._image_lock:
            image = self._latest_image
        if image is None:
            return None

        matrices = self._get_camera_matrices()
        if matrices is None:
            return None
        K, D, new_K = matrices

        frame = image.data
        ci = self.config.camera_info
        assert ci is not None
        undistorted = cv2.fisheye.undistortImage(frame, K, D, Knew=new_K)

        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        detector = cv2.aruco.ArucoDetector(aruco_dict)
        corners, ids, _ = detector.detectMarkers(undistorted)

        if ids is None:
            return None

        # Find the requested marker
        half = self.config.marker_size / 2.0
        obj_points = np.array([
            [-half,  half, 0],
            [ half,  half, 0],
            [ half, -half, 0],
            [-half, -half, 0],
        ], dtype=np.float32)

        for i, mid in enumerate(ids):
            if mid[0] == marker_id:
                image_points = corners[i].reshape(4, 2)
                success, rvec, tvec = cv2.solvePnP(
                    obj_points,
                    image_points,
                    new_K,
                    np.zeros((4, 1)),
                )
                if not success:
                    return None
                return rvec.flatten(), tvec.flatten(), undistorted

        return None

    @skill
    def align_to_marker(
        self,
        marker_id: int = 0,
        target_distance: float = 2.5,
        mode: str = "single",
        max_iterations: int = 5,
        tolerance_cm: float = 3.0,
        tolerance_deg: float = 1.0,
    ) -> str:
        """Align the robot precisely to an ArUco marker using the camera.

        Uses ArUco marker detection to compute the robot's position and
        orientation error relative to the marker, then issues corrective
        movements. Useful for precise docking, projector alignment, etc.

        Requires a printed ArUco marker (DICT_4X4_50) placed at the target
        location, and camera_info to be configured on the skill container.

        Args:
            marker_id: ArUco marker ID to align to (default 0, from DICT_4X4_50).
            target_distance: Desired distance from the marker in meters (default 2.5).
            mode: Alignment mode — "single" for one-shot correction (~1-2s),
                  "iterative" for repeated corrections until within tolerance (~5-10s),
                  "diagnose" to detect and report values without moving the robot.
            max_iterations: Maximum correction iterations in iterative mode (default 5).
            tolerance_cm: Position tolerance in cm for iterative mode (default 3.0).
            tolerance_deg: Angular tolerance in degrees for iterative mode (default 1.0).

        Example usage:

            align_to_marker(marker_id=0, target_distance=2.5)
            align_to_marker(marker_id=0, target_distance=2.0, mode="iterative")
            align_to_marker(marker_id=0, target_distance=2.5, mode="diagnose")
        """
        if self.config.camera_info is None:
            return "Error: camera_info not configured. Cannot use align_to_marker."

        # Safety caps — prevent large movements from a bad pose estimate
        _MAX_LATERAL_M   = 1.0
        _MAX_DISTANCE_M  = 1.5
        _MAX_YAW_DEG     = 30.0
        _MIN_VALID_DIST  = 0.3
        _MAX_VALID_DIST  = 8.0

        iterations = 1 if mode in ("single", "diagnose") else max_iterations

        for iteration in range(1, iterations + 1):
            logger.info(f"align_to_marker: iteration {iteration}/{iterations}")

            # Wait briefly for a fresh frame
            time.sleep(0.3)

            result = self._detect_aruco_pose(marker_id)
            if result is None:
                if iteration == 1:
                    return f"Error: ArUco marker ID {marker_id} not detected in camera view."
                logger.warning(f"Marker lost on iteration {iteration}, stopping alignment.")
                return (
                    f"Alignment stopped: marker lost after {iteration - 1} iteration(s)."
                )

            rvec, tvec, _ = result

            # tvec in camera frame: x=right, y=down, z=forward
            lateral_m        = float(tvec[0])
            distance_m       = float(tvec[2])
            distance_error_m = distance_m - target_distance

            # --- yaw: perpendicularity from rvec (not just bearing angle) ---
            # rvec encodes the full 3D orientation of the marker face relative to the camera.
            # Extracting the yaw component from the rotation matrix gives the true angle
            # the robot needs to rotate to face the screen squarely — even if the marker
            # appears centered in the image but the robot is standing at an angle.
            R, _ = cv2.Rodrigues(rvec)
            # Column 2 of R is the marker's surface normal in camera frame.
            # When perpendicular: R[0][2]=0, R[2][2]>0.
            # yaw_perp > 0 means marker tilts to the right → rotate right.
            yaw_perp_deg  = math.degrees(math.atan2(R[0][2], -R[2][2]))
            # Bearing angle kept for reference/diagnose comparison only
            yaw_bearing_deg = math.degrees(math.atan2(lateral_m, distance_m))

            logger.info(
                f"align_to_marker raw: tvec=[{tvec[0]:.3f}, {tvec[1]:.3f}, {tvec[2]:.3f}]m  "
                f"rvec=[{rvec[0]:.3f}, {rvec[1]:.3f}, {rvec[2]:.3f}]  "
                f"lateral={lateral_m:.3f}m  distance={distance_m:.3f}m  "
                f"dist_error={distance_error_m:.3f}m  "
                f"yaw_perp={yaw_perp_deg:.1f}°  yaw_bearing={yaw_bearing_deg:.1f}°"
            )

            # --- diagnose mode: report and exit without moving ---
            if mode == "diagnose":
                return (
                    f"Marker {marker_id} detected. "
                    f"lateral={lateral_m * 100:.1f}cm, "
                    f"distance={distance_m:.3f}m (error={distance_error_m * 100:.1f}cm), "
                    f"yaw_perp={yaw_perp_deg:.1f}° (perpendicularity), "
                    f"yaw_bearing={yaw_bearing_deg:.1f}° (bearing). "
                    f"tvec=[{tvec[0]:.3f}, {tvec[1]:.3f}, {tvec[2]:.3f}]m. "
                    f"No movement applied."
                )

            # --- sanity check on pose estimate ---
            if distance_m < _MIN_VALID_DIST or distance_m > _MAX_VALID_DIST:
                return (
                    f"Error: Pose estimate looks invalid — distance={distance_m:.2f}m "
                    f"(expected {_MIN_VALID_DIST}–{_MAX_VALID_DIST}m). "
                    f"Full tvec=[{tvec[0]:.3f}, {tvec[1]:.3f}, {tvec[2]:.3f}]. "
                    f"No movement applied. Try mode=diagnose to inspect raw values."
                )
            if abs(lateral_m) > distance_m:
                return (
                    f"Error: Marker appears >45° off-axis (lateral={lateral_m:.2f}m, "
                    f"distance={distance_m:.2f}m). Pose estimate may be unreliable. "
                    f"No movement applied."
                )

            # --- check tolerances (iterative mode early exit) ---
            distance_ok = abs(distance_error_m) < tolerance_cm / 100.0
            yaw_ok      = abs(yaw_perp_deg) < tolerance_deg
            lateral_ok  = abs(lateral_m) < tolerance_cm / 100.0

            if mode == "iterative" and distance_ok and yaw_ok and lateral_ok:
                return (
                    f"Alignment complete after {iteration} iteration(s). "
                    f"lateral={lateral_m * 100:.1f}cm, distance={distance_m:.2f}m, "
                    f"yaw_perp={yaw_perp_deg:.1f}°."
                )

            # --- apply corrections with direct velocity commands (bypasses A* planner) ---
            yaw_correction  = max(-_MAX_YAW_DEG,    min(_MAX_YAW_DEG,    yaw_perp_deg))
            lateral_correction = max(-_MAX_LATERAL_M, min(_MAX_LATERAL_M, -lateral_m))
            dist_correction = max(-_MAX_DISTANCE_M, min(_MAX_DISTANCE_M,  distance_error_m))

            # Velocities are conservative for fine alignment
            _YAW_VEL = 0.15  # rad/s — slow for precision, less overshoot
            _LAT_VEL = 0.08  # m/s — slow for precision
            _FWD_VEL = 0.15  # m/s

            # 1. Yaw — rotate to face the screen perpendicularly (using rvec, not bearing)
            if abs(yaw_correction) > 0.5:
                yaw_sign = 1.0 if yaw_correction > 0 else -1.0
                self._connection.move(
                    Twist(linear=Vector3(0, 0, 0), angular=Vector3(0, 0, yaw_sign * _YAW_VEL)),
                    duration=math.radians(abs(yaw_correction)) / _YAW_VEL,
                )
                time.sleep(0.5)

            # 2. Lateral — strafe to centre in front of the screen.
            #    Only applied in iterative mode — after yaw is corrected, lateral is
            #    well-defined (strafe is now parallel to the screen surface).
            #    In single mode, skip lateral; yaw correction naturally reduces it.
            if mode == "iterative" and abs(lateral_correction) > 0.02:
                lat_sign = 1.0 if lateral_correction > 0 else -1.0
                self._connection.move(
                    Twist(linear=Vector3(0, lat_sign * _LAT_VEL, 0), angular=Vector3(0, 0, 0)),
                    duration=abs(lateral_correction) / _LAT_VEL,
                )
                time.sleep(0.5)

            # 3. Distance — move forward/back along the corrected heading
            if abs(dist_correction) > 0.02:
                fwd_sign = 1.0 if dist_correction > 0 else -1.0
                self._connection.move(
                    Twist(linear=Vector3(fwd_sign * _FWD_VEL, 0, 0), angular=Vector3(0, 0, 0)),
                    duration=abs(dist_correction) / _FWD_VEL,
                )
                time.sleep(0.5)

        # Final measurement after all iterations
        result = self._detect_aruco_pose(marker_id)
        if result is not None:
            rvec_f, tvec_f, _ = result
            fl = float(tvec_f[0])
            fd = float(tvec_f[2])
            R_f, _ = cv2.Rodrigues(rvec_f)
            fy_perp    = math.degrees(math.atan2(R_f[0][2], -R_f[2][2]))
            fy_bearing = math.degrees(math.atan2(fl, fd))
            return (
                f"Alignment complete ({mode}, {iterations} iteration(s)). "
                f"Final: lateral={fl * 100:.1f}cm, distance={fd:.2f}m, "
                f"yaw_perp={fy_perp:.1f}° yaw_bearing={fy_bearing:.1f}°."
            )

        return f"Alignment applied ({mode}, {iterations} iteration(s)). Marker not visible for final check."

    @skill
    def execute_sport_command(self, command_name: str) -> str:
        if command_name not in _UNITREE_COMMANDS:
            suggestions = difflib.get_close_matches(
                command_name, _UNITREE_COMMANDS.keys(), n=3, cutoff=0.6
            )
            return f"There's no '{command_name}' command. Did you mean: {suggestions}"

        id_, _ = _UNITREE_COMMANDS[command_name]

        try:
            self._connection.publish_request(RTC_TOPIC["SPORT_MOD"], {"api_id": id_})
            return f"'{command_name}' command executed successfully."
        except Exception as e:
            logger.error(f"Failed to execute {command_name}: {e}")
            return "Failed to execute the command."


_commands = "\n".join(
    [f'- "{name}": {description}' for name, (_, description) in _UNITREE_COMMANDS.items()]
)

UnitreeSkillContainer.execute_sport_command.__doc__ = f"""Execute a Unitree sport command.

Example usage:

    execute_sport_command("FrontPounce")

Here are all the command names and what they do.

{_commands}
"""
