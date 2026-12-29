"""LiGuard motion replay. Run with Python 3.10+ and NumPy.

Synthetic positions are in meters. X points right and Z points behind the
scooter. No camera, network connection, or detector weights are required.
This research prototype is for offline experiments only.
"""

import argparse
from collections import deque
import math

import numpy as np


def rotation(yaw):
    return np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])


def scooter_position(speed, yaw_rate, seconds):
    """Rear camera frame: +X image right, +Z behind. Forward travel is -Z."""
    if abs(yaw_rate) < 1e-5:
        return np.array([0.0, -speed * seconds])
    angle = yaw_rate * seconds
    return np.array(
        [speed * (1 - math.cos(angle)) / yaw_rate, -speed * math.sin(angle) / yaw_rate]
    )


DIMENSIONS = {
    "person": (0.6, 0.6),
    "bicycle": (0.7, 1.8),
    "motorcycle": (0.9, 2.2),
    "car": (1.8, 4.5),
    "bus": (2.5, 10.0),
    "truck": (2.5, 8.0),
}


def footprint_gap(center_a, yaw_a, size_a, center_b, yaw_b, size_b):
    """SAT signed separation. <=0 means overlapping rectangles."""
    basis_a, basis_b = rotation(yaw_a), rotation(yaw_b)
    half_a, half_b = np.asarray(size_a) / 2, np.asarray(size_b) / 2
    delta = np.asarray(center_b) - center_a
    gaps = []
    for axis in (basis_a[:, 0], basis_a[:, 1], basis_b[:, 0], basis_b[:, 1]):
        radius_a = float(np.abs(axis @ basis_a) @ half_a)
        radius_b = float(np.abs(axis @ basis_b) @ half_b)
        gaps.append(abs(float(delta @ axis)) - radius_a - radius_b)
    return max(gaps)


def predict_collision(x, z, vx, vz, label, width, ego, config):
    horizon = config.get("horizon", 6.0)
    margin = config.get("safety_margin", 0.3)
    scooter_size = (
        config.get("scooter_width", 0.6) + 2 * margin,
        config.get("scooter_length", 1.2) + 2 * margin,
    )
    nominal_width, length = DIMENSIONS.get(label, (1.8, 4.5))
    target_size = (max(nominal_width, width), length)
    # Stereo observes the visible surface. Offset the nominal center away from
    # the rear camera by half the object's assumed length.
    target_center = np.array([x, z + length / 2])
    relative_position = np.array([x, z])
    relative_velocity = np.array([vx, vz])
    speed = ego.get("speed_mps")
    yaw_rate = ego.get("yaw_rate_rps") or 0.0
    # With speed input, fitted velocity is world-derived in the current camera
    # basis. Otherwise it is the rotation-compensated relative velocity.
    first_collision = None
    best_gap, best_time = math.inf, 0.0
    path, ego_path = [], []
    for t in np.arange(0.0, horizon + 0.001, 0.1):
        scooter_center = (
            scooter_position(speed, yaw_rate, t) if speed is not None else np.zeros(2)
        )
        object_center = target_center + relative_velocity * t
        gap = footprint_gap(
            scooter_center, yaw_rate * t, scooter_size, object_center, 0.0, target_size
        )
        if gap < best_gap:
            best_gap, best_time = gap, float(t)
        if gap <= 0 and first_collision is None:
            first_collision = float(t)
        if round(t * 10) % 5 == 0:
            path.append((relative_position + relative_velocity * t).round(3).tolist())
            ego_path.append(scooter_center.round(3).tolist())
    score = 0
    if first_collision is not None:
        score = round(
            100
            * max(0.0, min(1.0, (horizon - first_collision) / max(0.1, horizon - 1)))
        )
    elif best_gap < 1.0 and best_time > 0.1:
        score = round(30 * (1 - max(0.0, best_gap)))
    return dict(
        ttc=round(first_collision, 2) if first_collision is not None else None,
        clearance=round(best_gap, 2),
        closest_time=round(best_time, 2),
        score=score,
        collision_predicted=first_collision is not None,
        path=path,
        scooter_path=ego_path,
        reason=(
            "Predicted footprint overlap"
            if first_collision is not None
            else "Close pass" if score else "No overlap predicted"
        ),
    )


class MotionTracker:
    def __init__(self, config=None):
        self.history = {}
        self.alert_since = {}
        self.config = config or {}
        self.generation = None

    def update(
        self, track_id, now, x, z, width=1.8, label="car", ego=None, confidence=1.0
    ):
        ego = ego or dict(
            yaw=0.0,
            position=[0.0, 0.0],
            generation=0,
            speed_mps=None,
            yaw_rate_rps=None,
            quality="relative motion only",
        )
        if self.generation != ego["generation"]:
            self.history.clear()
            self.alert_since.clear()
            self.generation = ego["generation"]
        samples = self.history.setdefault(track_id, deque(maxlen=16))
        if samples and now - samples[-1][0] > 0.6:
            samples.clear()
            self.alert_since.pop(track_id, None)
        point = rotation(ego["yaw"]) @ np.array([x, z]) + np.asarray(ego["position"])
        samples.append((now, float(point[0]), float(point[1])))
        while samples and now - samples[0][0] > 1.2:
            samples.popleft()
        result = dict(
            x=round(x, 2),
            distance=round(z, 2),
            closing=None,
            ttc=None,
            clearance=None,
            score=0,
            alert=False,
            motion_ready=False,
            path=[],
            scooter_path=[],
            collision_predicted=False,
            closest_time=None,
            quality=ego["quality"],
            reason="Collecting motion samples",
        )
        if len(samples) < 4 or now - samples[0][0] < 0.3:
            return result
        mean_t = sum(s[0] for s in samples) / len(samples)
        denominator = sum((s[0] - mean_t) ** 2 for s in samples)
        velocity = np.array(
            [
                sum((s[0] - mean_t) * s[axis] for s in samples) / denominator
                for axis in (1, 2)
            ]
        )
        mean_position = np.mean([[s[1], s[2]] for s in samples], axis=0)
        residual = max(
            np.linalg.norm(np.array(s[1:]) - mean_position - velocity * (s[0] - mean_t))
            for s in samples
        )
        if (
            residual > 0.35 + 0.025 * z
            or np.linalg.norm(velocity) > 60
            or confidence < 0.45
        ):
            self.alert_since.pop(track_id, None)
            result["reason"] = "Unstable measurements — prediction unavailable"
            return result
        vx, vz = rotation(ego["yaw"]).T @ velocity
        closing = -(vz + (ego["speed_mps"] or 0.0))
        prediction = predict_collision(x, z, vx, vz, label, width, ego, self.config)
        result.update(
            prediction,
            closing=round(float(closing), 2),
            motion_ready=True,
            fit_error=round(float(residual), 3),
            vx=float(vx),
            vz=float(vz),
            object_width=float(width),
        )
        # Cars get an earlier warning after the same stable motion fit.
        is_car = label.replace("simulated ", "") == "car"
        threshold, confirmation = (45, 0.1) if is_car else (65, 0.3)
        eligible = (
            prediction["collision_predicted"] and prediction["score"] >= threshold
        )
        if eligible:
            self.alert_since.setdefault(track_id, now)
        else:
            self.alert_since.pop(track_id, None)
        result["alert"] = (
            eligible and now - self.alert_since.get(track_id, now) >= confirmation
        )
        result["warning_threshold"] = threshold
        result["warning_confirmation_s"] = confirmation
        return result

    def prune(self, now):
        for key in list(self.history):
            if now - self.history[key][-1][0] > 2:
                del self.history[key]
                self.alert_since.pop(key, None)


def replay(offset, closing_speed):
    """Return the final estimate after 21 samples taken at 10 Hz."""
    tracker = MotionTracker()
    for frame in range(21):
        now = frame / 10
        distance = 10 - closing_speed * now
        result = tracker.update(1, now, offset, distance)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offset", type=float, help="Lateral offset in meters")
    parser.add_argument(
        "--speed",
        type=float,
        default=3.0,
        help="Closing speed in m/s. Negative means receding.",
    )
    args = parser.parse_args()
    if not math.isfinite(args.speed) or abs(args.speed) >= 5:
        parser.error("Choose a speed between -5 and 5 m/s, exclusive.")
    if args.offset is not None and not math.isfinite(args.offset):
        parser.error("Offset must be finite.")
    offsets = (0.0, 5.0) if args.offset is None else (args.offset,)
    print("Synthetic replay at t = 2.0 s")
    for offset in offsets:
        result = replay(offset, args.speed)
        ttc = result["ttc"]
        overlap = "none" if ttc is None else f"{ttc:.1f} s"
        print(
            f"offset {offset:5.1f} m | overlap in {overlap:>6} | "
            f"score {result['score']:3} | alert {result['alert']}"
        )


if __name__ == "__main__":
    main()
