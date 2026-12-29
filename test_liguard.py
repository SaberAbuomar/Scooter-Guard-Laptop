"""Regression checks for the hardware-free LiGuard replay."""

from liguard import MotionTracker, footprint_gap, predict_collision, replay


def test_footprints_overlap_and_separate():
    assert footprint_gap([0, 0], 0, [1, 2], [0, 1], 0.2, [1, 2]) < 0
    assert footprint_gap([0, 0], 0, [1, 2], [4, 1], 0.2, [1, 2]) > 0


def test_collision_occurs_before_object_reaches_center_plane():
    prediction = predict_collision(0, 6, 0, -3, "car", 1.8, {}, {})
    assert prediction["collision_predicted"]
    assert prediction["ttc"] < 2


def test_safe_overtake_has_no_overlap():
    prediction = predict_collision(4, 8, 0, -4, "car", 1.8, {}, {})
    assert not prediction["collision_predicted"]
    assert prediction["score"] == 0


def test_lateral_pedestrian_crossing_is_detected():
    prediction = predict_collision(4, 0.7, -1, 0, "person", 0.6, {}, {})
    assert prediction["collision_predicted"]
    assert 2 < prediction["ttc"] < 5


def test_turning_ego_changes_intersection():
    straight = predict_collision(
        0, 8, 2.5, -5, "car", 1.8, {"speed_mps": 4, "yaw_rate_rps": 0}, {}
    )
    turning = predict_collision(
        0, 8, 2.5, -5, "car", 1.8, {"speed_mps": 4, "yaw_rate_rps": 0.5}, {}
    )
    assert not straight["collision_predicted"]
    assert turning["collision_predicted"]


def trajectory(x, speed):
    tracker = MotionTracker()
    for n in range(21):
        now = n * 0.1
        result = tracker.update(1, now, x, 10 - speed * now)
    return tracker, result


def test_approach_warns():
    _, result = trajectory(0, 3)
    assert result["alert"]
    assert result["score"] >= 65
    assert abs(result["closing"] - 3) < 0.01


def test_offset_pass_does_not_warn():
    _, result = trajectory(5, 3)
    assert result["score"] == 0
    assert not result["alert"]


def test_receding_and_stationary_do_not_warn():
    for speed in [-2, 0]:
        _, result = trajectory(0, speed)
        assert result["score"] == 0
        assert not result["alert"]


def test_gap_resets_motion_and_alert():
    tracker, _ = trajectory(0, 3)
    result = tracker.update(1, 4, 0, 3)
    assert not result["motion_ready"]
    assert not result["alert"]


def test_car_warns_earlier_than_previous_policy_on_same_approach():
    tracker = MotionTracker()
    first = None
    for n in range(60):
        now = n * 0.05
        r = tracker.update(1, now, 0, 12 - 2 * now, label="car")
        if r["alert"] and first is None:
            first = now
            assert r["collision_predicted"]
            assert 45 <= r["score"] < 65
            assert r["ttc"] > 3
    assert first is not None and first < 2.1


def test_car_short_confirmation_still_needs_stable_motion():
    tracker = MotionTracker()
    for n in range(3):
        r = tracker.update(1, n * 0.1, 0, 5 - n * 0.3, label="car")
        assert not r["alert"]
        assert not r["motion_ready"]
    for n in range(3, 6):
        r = tracker.update(1, n * 0.1, 0, 5 - n * 0.3, label="car")
    assert r["alert"]
    assert r["warning_confirmation_s"] == 0.1


def test_pedestrian_keeps_original_warning_policy():
    tracker = MotionTracker()
    for n in range(10):
        r = tracker.update(1, n * 0.1, 0, 6 - n * 0.2, label="person")
    assert r["warning_threshold"] == 65
    assert r["warning_confirmation_s"] == 0.3


def test_equal_closing_speed_different_paths():
    direct, passing = replay(0, 3), replay(5, 3)
    assert direct["closing"] == passing["closing"] == 3
    assert direct["alert"] and not passing["alert"]
    assert direct["ttc"] == 1.1
    assert passing["ttc"] is None
