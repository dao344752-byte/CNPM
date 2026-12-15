
import importlib.util
import math
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest


# ==========================================
# 1. MOCK DEPENDENCIES
# ==========================================

# Use real NumPy for image and geometry operations.
# Mock OpenCV and Ultralytics to avoid requiring
# their heavy dependencies in GitHub Actions.

fake_cv2 = ModuleType("cv2")

fake_ultralytics = ModuleType("ultralytics")
fake_ultralytics.YOLO = object

module_path = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "vehicle_detector.py"
)

spec = importlib.util.spec_from_file_location(
    "vehicle_detector_under_test",
    module_path
)

with patch.dict(sys.modules, {
    "cv2": fake_cv2,
    "ultralytics": fake_ultralytics,
}):
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

VehicleDetector = module.VehicleDetector


# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================

def make_box(class_id, confidence, bbox):
    """
    Simulate YOLOv8 bounding-box output.

    Source code accesses:
        box.cls[0]
        box.conf[0]
        box.xyxy[0].cpu().numpy().tolist()
    """

    coordinates = Mock()

    coordinates.cpu.return_value.numpy.return_value.tolist.return_value = (
        list(bbox)
    )

    return SimpleNamespace(
        cls=[class_id],
        conf=[confidence],
        xyxy=[coordinates]
    )


def make_detector(boxes):
    model = Mock(
        return_value=[
            SimpleNamespace(boxes=boxes)
        ]
    )

    return VehicleDetector(model), model


def make_frame():
    """
    Real BGR image:
        Height = 600
        Width  = 1000
        Channels = 3
    """

    return np.zeros(
        (600, 1000, 3),
        dtype=np.uint8
    )


# Synthetic ego-lane boundaries projected
# onto the image.

LANE_BOUNDS = {
    "v": [180.0, 599.0],
    "left_u": [300.0, 300.0],
    "right_u": [700.0, 700.0]
}


# ==========================================
# GROUP A: THREAT CLASSIFICATION
# ==========================================

# TEST 1
def test_danger_when_vehicle_close():
    result = VehicleDetector._threat(
        "car",
        5.0,
        True
    )

    assert result == "DANGER"


# TEST 2
def test_warning_when_vehicle_near():
    result = VehicleDetector._threat(
        "car",
        12.0,
        True
    )

    assert result == "WARNING"


# TEST 3
def test_safe_when_vehicle_far():
    result = VehicleDetector._threat(
        "car",
        25.0,
        True
    )

    assert result == "SAFE"


# TEST 4
def test_safe_when_outside_lane():
    result = VehicleDetector._threat(
        "car",
        4.0,
        False
    )

    assert result == "SAFE"


# TEST 5
def test_traffic_sign_is_safe():
    result = VehicleDetector._threat(
        "stop sign",
        3.0,
        True
    )

    assert result == "SAFE"


# ==========================================
# GROUP B: PROJECTED LANE CLASSIFICATION
# ==========================================

# TEST 6
# Vehicle at image center and inside ego lane.
def test_center_vehicle_in_lane():
    result = VehicleDetector._in_lane_projected(
        LANE_BOUNDS,
        x1=450,
        x2=550,
        y2=480
    )

    assert result is True


# TEST 7
# Distant vehicle still inside projected lane.
def test_distant_center_vehicle_in_lane():
    result = VehicleDetector._in_lane_projected(
        LANE_BOUNDS,
        x1=450,
        x2=550,
        y2=400
    )

    assert result is True


# TEST 8
# Vehicle outside right lane boundary.
def test_vehicle_outside_lane():
    result = VehicleDetector._in_lane_projected(
        LANE_BOUNDS,
        x1=800,
        x2=950,
        y2=480
    )

    assert result is False


# TEST 9
# Bounding box lies above the projected lane area.
def test_vehicle_above_horizon():
    result = VehicleDetector._in_lane_projected(
        LANE_BOUNDS,
        x1=450,
        x2=550,
        y2=100
    )

    # The geometry is unavailable at this image row.
    assert result is None


# TEST 10
# Missing lane bounds must not be classified
# automatically as inside the ego lane.
def test_missing_lane_bounds():
    result = VehicleDetector._in_lane_projected(
        None,
        x1=450,
        x2=550,
        y2=480
    )

    assert result is None


# ==========================================
# GROUP C: YOLO RESULT PROCESSING
# ==========================================

# TEST 11
# Detections must be sorted by estimated distance.
def test_detect_sorted_by_distance():
    boxes = [
        make_box(
            2,
            0.90,
            (450, 350, 550, 480)
        ),
        make_box(
            7,
            0.95,
            (400, 350, 600, 500)
        ),
    ]

    detector, model = make_detector(boxes)

    results = detector.detect(
        make_frame(),
        lane_bounds=LANE_BOUNDS
    )

    assert len(results) == 2

    assert results[0]["class"] == "truck"
    assert results[1]["class"] == "car"

    assert (
        results[0]["distance"]
        < results[1]["distance"]
    )

    assert results[0]["lane_check"] == "projected"
    assert results[1]["lane_check"] == "projected"

    model.assert_called_once()


# TEST 12
# Invalid detections must be discarded.
def test_detect_filters_invalid_boxes():
    boxes = [
        # Unsupported YOLO class
        make_box(
            99,
            0.90,
            (450, 350, 550, 480)
        ),

        # Bounding box too small
        make_box(
            2,
            0.90,
            (490, 350, 496, 360)
        ),

        # Bounding box too wide
        make_box(
            2,
            0.90,
            (100, 350, 900, 500)
        ),
    ]

    detector, model = make_detector(boxes)

    results = detector.detect(make_frame())

    assert results == []

    model.assert_called_once()


# TEST 13
# Verify detection metadata returned by YOLO.
def test_detect_returns_correct_metadata():
    boxes = [
        make_box(
            2,
            0.90,
            (450, 350, 550, 480)
        )
    ]

    detector, model = make_detector(boxes)

    results = detector.detect(
        make_frame(),
        lane_bounds=LANE_BOUNDS
    )

    assert len(results) == 1

    detection = results[0]

    # Object properties
    assert detection["class"] == "car"

    assert detection["bbox"] == (
        450, 350, 550, 480
    )

    assert detection["confidence"] == pytest.approx(
        0.90
    )

    assert detection["center"] == (500, 415)

    # Distance uses the new camera FOV model.
    focal = 500.0 / math.tan(
        math.radians(100.0 / 2.0)
    )

    expected_distance = round(
        (1.8 * focal) / 100.0,
        1
    )

    assert detection["distance"] == pytest.approx(
        expected_distance
    )

    # Lane classification
    assert detection["in_lane"] is True

    assert detection["lane_check"] == "projected"

    assert detection["threat"] == "DANGER"

    # Position metadata
    assert detection["side"] == "right"

    assert detection["relative_x"] == pytest.approx(
        0.0
    )

    assert detection["relative_y"] == pytest.approx(
        1.0 - 415 / 600
    )

    # YOLO invocation
    model.assert_called_once()

    args, kwargs = model.call_args

    assert args[0].shape == (600, 1000, 3)

    assert kwargs["conf"] == pytest.approx(0.40)
    assert kwargs["verbose"] is False
    assert kwargs["device"] == "cpu"
