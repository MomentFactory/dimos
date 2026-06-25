# `align_to_marker` — Development Log

## Goal

Mount a projector on the Unitree Go2 quadruped and have it reliably project onto a fixed screen. The robot needs to arrive at a repeatable position and orientation in front of the screen on every run, within ~2–3cm / ~1° accuracy at ~2.5m distance.

---

## Why Odometry Alone Is Not Enough

The existing navigation stack (`navigate_to_coordinates` + `rotate_to_yaw`) uses wheel odometry. After multiple laps, drift accumulates:
- **Position drift**: a few cm per run, compounding over time
- **Yaw drift**: 1–3° per run

At 2.5m distance, a 3° yaw error causes ~13cm of lateral shift on the screen — clearly visible in a projected image. A 5cm position error causes a similar shift.

ArUco markers solve this by giving ground-truth pose relative to the marker, independent of the robot's odometry history.

---

## Hardware & Camera

- **Robot:** Unitree Go2 quadruped
- **Camera:** Front-facing fisheye, 1280×720
- **Lens model:** Equidistant (fisheye) — **not** a standard pinhole lens
- **Calibration:**
  - `K = [797.5, 0, 643.5, 0, 796.5, 349.3, 0, 0, 1]`
  - `D = [-0.073, -0.023, -0.007, 0.009]` (4-coefficient fisheye)
- **Library:** OpenCV 4.13, `cv2.aruco` available
- **Marker:** ArUco `DICT_4X4_50`, ID 0, 10cm × 10cm, printed on paper

---

## Iteration 1 — Initial Implementation

### Design

Added `align_to_marker()` as a `@skill` on `UnitreeSkillContainer`. Used `relative_move()` (the existing A*-backed navigation skill) for corrections.

Pipeline:
1. Grab latest camera frame
2. Undistort with `cv2.fisheye.undistortImage()`
3. Detect ArUco marker with `cv2.aruco.ArucoDetector`
4. Estimate pose with `cv2.aruco.estimatePoseSingleMarkers()`
5. Extract `lateral = tvec[0]`, `distance = tvec[2]`, `yaw_error = atan2(lateral, distance)`
6. Apply three corrections in sequence: yaw → lateral → distance via `relative_move()`

### What Failed

```
19:25:53.473[err] Exception in RPC handler: module 'cv2.aruco' has no attribute 'estimatePoseSingleMarkers'
```

**Root cause:** `cv2.aruco.estimatePoseSingleMarkers` was **removed in OpenCV 4.7+**. We have OpenCV 4.13.

### Fix

Replaced with `cv2.solvePnP()` using explicit 3D object points for the marker corners:

```python
half = marker_size / 2.0
obj_points = np.array([
    [-half,  half, 0],   # top-left
    [ half,  half, 0],   # top-right
    [ half, -half, 0],   # bottom-right
    [-half, -half, 0],   # bottom-left
], dtype=np.float32)

image_points = corners[i].reshape(4, 2)
success, rvec, tvec = cv2.solvePnP(obj_points, image_points, new_K, np.zeros((4, 1)))
```

`solvePnP` returns the same `rvec`/`tvec` format — no other code changes needed.

---

## Iteration 2 — A* Planner Crashes

### What Failed

After fixing the OpenCV issue, the skill ran but crashed the navigation planner:

```
19:45:37.084[err] Exception in RPC handler for ReplanningAStarPlanner/set_goal:
19:45:37.087[inf] SKILL relative_move result=EXCEPTION
19:45:37.087[inf] SKILL align_to_marker result=EXCEPTION
```

**Root cause:** `relative_move()` calls `self._navigation.set_goal()` (the A* planner). The corrections are applied in rapid sequence:

1. Yaw correction (4.3°) → sent to planner → planner says "close enough" in ~100ms
2. Lateral correction immediately follows → planner hasn't reset state → **exception**

The planner is designed for navigation goals, not rapid fine-alignment corrections. Small goals (< 5°, < 10cm) trip it into race conditions.

**Additional problem:** The A* planner applies obstacle avoidance. A small correction input can cause the robot to path-plan around an obstacle and end up far from the intended position.

### Fix

Bypassed the A* planner entirely using **direct velocity commands** via the WebRTC `rt/wirelesscontroller` topic.

Added `move(twist, duration)` to `GO2ConnectionSpec`:

```python
class GO2ConnectionSpec(Spec, Protocol):
    def publish_request(self, topic: str, data: dict[str, Any]) -> dict[Any, Any]: ...
    def move(self, twist: Twist, duration: float = 0.0) -> bool: ...  # NEW
```

`GO2Connection.move()` already existed (line 325 of `go2/connection.py`) — it just wasn't exposed in the spec. Now `UnitreeSkillContainer` can call `self._connection.move(twist, duration)` directly.

Corrections now work like this:

```python
# Yaw: rotate at 0.3 rad/s for calculated duration
self._connection.move(
    Twist(angular=Vector3(0, 0, yaw_sign * _YAW_VEL)),
    duration=math.radians(abs(yaw_correction)) / _YAW_VEL,
)

# Distance: move forward/back at 0.15 m/s
self._connection.move(
    Twist(linear=Vector3(fwd_sign * _FWD_VEL, 0, 0)),
    duration=abs(dist_correction) / _FWD_VEL,
)
```

---

## Iteration 3 — Robot Navigated Far in Wrong Direction

### What Happened

With the planner bypassed, the skill ran successfully but the robot traveled several meters in the wrong direction and the final state was much worse than the starting state:

```
Final: lateral=73.3cm, distance=1.81m, yaw_error=22.0°
```
(Started at: lateral=9.7cm, distance=1.314m, yaw_error=4.2°)

### Diagnosis — Adding `diagnose` Mode

Could not determine what was wrong without seeing the raw tvec values. Added `mode="diagnose"` — detects the marker and **returns all raw values without moving**:

```bash
dimos mcp call align_to_marker --arg marker_id=0 --arg target_distance=2.5 --arg mode=diagnose
```

```
Marker 0 detected. lateral=9.7cm, distance=1.314m (error=-118.6cm), yaw_error=4.2°.
tvec=[0.097, -0.013, 1.314]m. No movement applied.
```

The pose estimate looked physically reasonable. The large movements were happening despite correct detection.

### Root Causes Found

**1. `balance=1.0` in fisheye undistortion was causing distorted corner positions near the image edges.**

With `balance=1.0`, `cv2.fisheye.estimateNewCameraMatrixForUndistortRectify` keeps all original pixels including heavily stretched border regions. The marker was placed in the bottom-left corner (at the image edge), where undistortion is most inaccurate. This produced an incorrect `new_K` and thus an inaccurate pose estimate from `solvePnP`.

**Fix:** Changed `balance=1.0` → `balance=0.0`. This crops to the well-calibrated central region, producing the most accurate `new_K`.

**2. No sanity checks — garbage pose estimates sent directly to robot.**

If `solvePnP` returned an unreasonable distance (e.g. `tvec[2] = -0.5m` or `tvec[2] = 15m`), `distance_error = tvec[2] - 2.5` would be a large number and the robot would travel far.

**Fix:** Added sanity checks before any movement:
```python
if distance_m < 0.3 or distance_m > 8.0:
    return "Error: Pose estimate invalid — distance={distance_m:.2f}m. No movement applied."
if abs(lateral_m) > distance_m:
    return "Error: Marker appears >45° off-axis. No movement applied."
```

**3. Corrections capped to safe maximums**:
```python
_MAX_YAW_DEG    = 30.0°
_MAX_LATERAL_M  = 1.0m
_MAX_DISTANCE_M = 1.5m
```

**4. Indentation bug — corrections were outside the `for` loop.**

The correction block had a subtle indentation error that placed it outside the `for iteration in range(...)` loop, meaning the corrections were computed but only applied after the loop ended. Fixed by correcting indentation.

---

## Iteration 4 — Marker Placement Was Bottom-Left (Wrong)

### What Happened

Diagnose showed `lateral=61.6cm` even though the robot appeared roughly in front of the screen. After single correction: `lateral=73.3cm`. Getting worse.

### Root Cause

The ArUco marker was placed at the **bottom-left corner of the screen**. The alignment skill tries to center the robot relative to the marker. A marker at the bottom-left means:
- Correcting lateral "centering" would position the robot in front of the **bottom-left corner**, not the screen center
- After a yaw rotation, the lateral offset direction shifts, making subsequent corrections inconsistent

### Fix

Moved the marker to the **center of the screen**. With a centered marker:
- `lateral ≈ 0` when robot is directly in front of screen
- Yaw correction = "face screen perpendicularly"
- Distance correction = "set depth from screen"
- Lateral naturally approaches zero after yaw, so explicit lateral correction is not needed

After moving the marker to center, diagnose immediately confirmed:
```
lateral=9.7cm, distance=1.314m, yaw_error=4.2°
```
Small lateral offset, small yaw — physically consistent with "approximately in front of the screen."

---

## Iteration 5 — Sequential Corrections Invalidate Each Other

### What Happened

With the marker centered, the corrections were:
1. Yaw: rotate 4.2°
2. Lateral: strafe 9.7cm
3. Distance: back up 1.19m

After running, the final state was lateral=73.3cm — much worse than the start.

### Root Cause

The three corrections were computed from a **single snapshot**, then applied sequentially. Each move changes the robot's pose, making subsequent corrections stale:

- After yaw rotation (4.2°), the robot's heading changed. The "lateral" direction in camera frame is no longer aligned with the robot's strafe axis.
- After the lateral strafe, the distance from the marker has shifted.
- The distance backup then moves the robot along its **current** heading (after yaw rotation), not along the original camera Z-axis.

Small errors compound: a 4.2° yaw error combined with 1.19m of backup causes ~8.7cm of lateral shift. But the actual observed shift was much larger, suggesting the lateral correction was also making things worse.

**Camera images confirmed this:** Images 1 and 2 showed the whiteboard moving from the left half of frame (Image 1, robot close to screen) to the far right edge (Image 2, robot backed up but heavily off-center).

### Fix

**Removed the lateral correction entirely.** For a centered marker:
- After yaw correction, lateral ≈ 0 (naturally)
- Lateral strafe before/during distance backup compounds errors
- For projector use, yaw + distance is sufficient

**Added 0.5s settle delay between corrections:**
```python
self._connection.move(...)  # yaw
time.sleep(0.5)             # let robot settle
self._connection.move(...)  # distance
time.sleep(0.5)
```

**Updated correction order:** yaw first, then distance. Moving distance along a freshly-corrected heading is more accurate than doing it before the heading is corrected.

---

## Iteration 6 — Yaw Going in Wrong Direction

### What Happened

Images 1→2 (previous attempt) showed the robot rotating LEFT and the whiteboard ending up at the far right edge of frame. With the new fix, images 3→4 showed the whiteboard still at the right side but less severely.

### Root Cause

Tracing the sign chain for a marker to the RIGHT of center (`tvec[0] = +0.097`, `yaw_error = +4.2°`):

```
yaw_correction = -yaw_error_deg = -4.2°   (intended: rotate right)
yaw_sign = -1.0
angular.z = -1.0 * 0.3 = -0.3 rad/s
```

In `UnitreeWebRTCConnection.move()`:
```python
rx = -yaw = -(-0.3) = +0.3
```

On the Go2 joystick, **positive `rx` = rotate LEFT**. So the robot was rotating LEFT when it needed to rotate RIGHT — exactly opposite.

Images 3 and 4 confirmed this: after the "fix" to 0.15 rad/s, the whiteboard shifted from left to right (correct direction, improved) but still overshot noticeably.

### Fix

Flipped the sign of `yaw_correction`:

```python
# Before (wrong):
yaw_correction = max(-_MAX_YAW_DEG, min(_MAX_YAW_DEG, -yaw_error_deg))

# After (correct):
yaw_correction = max(-_MAX_YAW_DEG, min(_MAX_YAW_DEG, yaw_error_deg))
```

---

## Iteration 7 — Overshoot at Correct Direction

### What Happened

With the sign corrected, the robot now rotated in the right direction (confirmed via images). However it overshot: a 4.2° correction ended up with ~10-15° of residual error in the opposite direction.

### Root Cause

**Robot inertia:** For very short durations (< 0.3s), the robot never reaches the commanded velocity but still overshoots due to acceleration/deceleration. A 4.2° correction at `0.3 rad/s` takes only `0.24s` — too brief for stable open-loop control.

### Fix

Halved `_YAW_VEL` from `0.3` → `0.15 rad/s`:
```python
_YAW_VEL = 0.15  # rad/s — slower = less inertia at stop, more precise
```

A 4.2° correction now takes `radians(4.2°) / 0.15 = 0.49s` — long enough for the robot to reach a stable velocity and stop cleanly.

**Images 3→4 comparison:** After this fix, the whiteboard was visibly more face-on in image 4 and the marker more centered vs image 2. Still a small residual, suggesting `iterative` mode is the right production approach.

---

## Current State & Recommended Usage

### CLI Testing

```bash
# Step 1: Verify pose estimate without moving
dimos mcp call align_to_marker --arg marker_id=0 --arg target_distance=2.5 --arg mode=diagnose

# Step 2: Single correction
dimos mcp call align_to_marker --arg marker_id=0 --arg target_distance=2.5 --arg mode=single

# Step 3: Iterative (recommended for production)
dimos mcp call align_to_marker --arg marker_id=0 --arg target_distance=2.5 --arg mode=iterative --arg max_iterations=3
```

### In Scenario (`simple_walk.yaml`)

```yaml
- skill: navigate_to_coordinates
  args: { x: -0.83, y: -1.27, yaw: 0.0 }

- skill: rotate_to_yaw
  args: { target_degrees: 0.0 }

- skill: align_to_marker
  args: { marker_id: 0, target_distance: 2.5, mode: single }
```

### Parameter Reference

| Parameter | Default | Notes |
|---|---|---|
| `marker_id` | `0` | ArUco DICT_4X4_50 marker ID |
| `target_distance` | `2.5` | Distance from marker to robot in meters |
| `mode` | `"single"` | `diagnose` / `single` / `iterative` |
| `max_iterations` | `5` | Iterative mode only |
| `tolerance_cm` | `3.0` | Convergence threshold in cm |
| `tolerance_deg` | `1.0` | Convergence threshold in degrees |

### Velocities (tuned for precision)

| Axis | Velocity | Rationale |
|---|---|---|
| Yaw | `0.15 rad/s` | Slow enough to avoid overshoot on short corrections |
| Forward/back | `0.15 m/s` | Conservative for fine positioning |

---

## Key Lessons

| # | Finding |
|---|---|
| 1 | `estimatePoseSingleMarkers` removed in OpenCV 4.7+ — use `solvePnP` |
| 2 | The A* planner is unsuitable for rapid fine corrections — use direct `connection.move()` |
| 3 | `balance=1.0` in fisheye undistortion stretches edge pixels — use `balance=0.0` |
| 4 | Always add a `diagnose` mode before any skill that moves the robot |
| 5 | Sanity check pose estimates before applying corrections |
| 6 | Sequential corrections computed from one snapshot invalidate each other — keep corrections minimal and independent |
| 7 | Lateral correction is counterproductive when marker is at screen center — skip it |
| 8 | Go2 yaw sign convention: positive `angular.z` → `rx = -angular.z` → positive `rx` = rotate LEFT |
| 9 | Open-loop yaw at `0.3 rad/s` for 0.24s causes inertia overshoot — use `0.15 rad/s` |
| 10 | Marker placement matters: center of screen, not corner |

---

## Open Items

- **Iterative mode production testing** — run `mode=iterative, max_iterations=3` to confirm convergence
- **Projector offset calibration** — the projector won't be co-located with the camera; need to measure the physical offset and compensate in the target pose
- **`rvec`-based yaw** — `solvePnP` returns `rvec` which encodes the marker's actual orientation. Using `R[0][2]` from the Rodrigues matrix for yaw may be more accurate than `atan2(lateral, distance)` at large angles
- **Vertical alignment** — currently ignored (robot can't fly). If the projector needs vertical adjustment, `BodyHeight` sport command could provide coarse correction
