
"""
vehicle_detector.py
-------------------
Detects vehicles, pedestrians and traffic signs from a single BGR frame
using YOLOv8 (ultralytics).

Uses projected ego-lane boundaries to classify objects in the ego lane.
No simulator actor data is used for object detection.
"""

import math

import cv2
import numpy as np
from ultralytics import YOLO


class VehicleDetector:
    REAL_WIDTHS = {
        'car': 1.8,
        'truck': 2.5,
        'bus': 2.5,
        'motorcycle': 0.8,
        'bicycle': 0.6,
        'person': 0.5,
        'traffic light': 0.35,
        'stop sign': 0.75,
    }

    FOV_DEG = 100.0

    CLASSES = {
        0: 'person',
        1: 'bicycle',
        2: 'car',
        3: 'motorcycle',
        5: 'bus',
        7: 'truck',
        9: 'traffic light',
        11: 'stop sign',
    }

    VEHICLE_CLASSES = {'car', 'truck', 'bus', 'motorcycle', 'bicycle', 'person'}

    LANE_OVERLAP_THRESHOLD = 0.6

    LANE_MARGIN_RATIO = 0.04

    def __init__(self, model: YOLO):
        self.model = model

    @staticmethod
    def _in_lane_projected(bounds, x1, x2, y2):
        """
        Classify vehicle using projected ego-lane boundaries.
        Uses bbox bottom center and overlap ratio.
        """

        if bounds is None:
            return None

        required_keys = ('v', 'left_u', 'right_u')

        if not all(key in bounds for key in required_keys):
            return None

        v = np.asarray(bounds['v'], dtype=np.float32)
        left = np.asarray(bounds['left_u'], dtype=np.float32)
        right = np.asarray(bounds['right_u'], dtype=np.float32)

        if len(v) < 2 or len(left) != len(v) or len(right) != len(v):
            return None

        if not (
            np.all(np.isfinite(v))
            and np.all(np.isfinite(left))
            and np.all(np.isfinite(right))
        ):
            return None

        order = np.argsort(v)
        v = v[order]
        left = left[order]
        right = right[order]

        if y2 < v[0] or y2 > v[-1]:
            return None

        left_u = float(np.interp(y2, v, left))
        right_u = float(np.interp(y2, v, right))

        if right_u <= left_u:
            return None

        bbox_width = x2 - x1

        if bbox_width <= 0:
            return False

        lane_width = right_u - left_u
        margin = lane_width * VehicleDetector.LANE_MARGIN_RATIO

        effective_left = left_u + margin
        effective_right = right_u - margin

        if effective_right <= effective_left:
            return False

        bottom_center = (x1 + x2) / 2.0

        overlap_width = max(
            0.0,
            min(x2, effective_right) - max(x1, effective_left)
        )

        overlap_ratio = overlap_width / bbox_width

        center_inside = (
            effective_left <= bottom_center <= effective_right
        )

        # Accept a vehicle when its ground-contact center is
        # inside the ego lane and sufficient bbox overlap exists.
        return (
            center_inside
            and overlap_ratio >= VehicleDetector.LANE_OVERLAP_THRESHOLD
        )


    @staticmethod
    def _estimate_distance(name, bbox_width, focal):
        real_width = VehicleDetector.REAL_WIDTHS.get(name, 1.8)
        distance = (real_width * focal) / max(bbox_width, 1)

        return round(distance, 1)

    @staticmethod
    def _threat(name, dist, in_lane):
        if name not in VehicleDetector.VEHICLE_CLASSES:
            return 'SAFE'

        if not in_lane:
            return 'SAFE'

        if dist < 8:
            return 'DANGER'

        if dist < 18:
            return 'WARNING'

        return 'SAFE'

    def detect(self, frame: np.ndarray, lane_bounds=None) -> list[dict]:

        if frame is None or not isinstance(frame, np.ndarray):
            return []

        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Expected a BGR image with shape (H, W, 3).")

        h, w = frame.shape[:2]

        if h <= 0 or w <= 0:
            return []

        # Horizontal focal length in pixels.
        focal = (w / 2.0) / math.tan(math.radians(self.FOV_DEG / 2.0))

        # Ultralytics returns box.xyxy coordinates mapped to the original
        # input image dimensions for its standard prediction API.
        results = self.model(frame, conf=0.40, verbose=False, device='cpu')

        detections = []

        for result in results:
            if result.boxes is None:
                continue

            for box in result.boxes:
                cid = int(box.cls[0])

                if cid not in self.CLASSES:
                    continue

                name = self.CLASSES[cid]
                confidence = float(box.conf[0])

                # Original-frame pixel coordinates.
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().tolist()

                x1 = float(np.clip(x1, 0, w - 1))
                x2 = float(np.clip(x2, 0, w - 1))
                y1 = float(np.clip(y1, 0, h - 1))
                y2 = float(np.clip(y2, 0, h - 1))

                bbox_width = x2 - x1
                bbox_height = y2 - y1

                if bbox_width < 12 or bbox_height < 12:
                    continue

                # Filter extremely wide detections.
                if bbox_width > w * 0.7:
                    continue

                cx = (x1 + x2) / 2.0
                cy = (y1 + y2) / 2.0

                distance = self._estimate_distance(name, bbox_width, focal)

                # Lane classification.
                in_lane = False
                lane_check = 'unavailable'

                if name in self.VEHICLE_CLASSES:
                    projected_result = self._in_lane_projected(lane_bounds, x1, x2, y2)

                    if projected_result is not None:
                        in_lane = projected_result
                        lane_check = 'projected'

                # Threat classification.
                threat = self._threat(name, distance, in_lane)

                detections.append({
                    'bbox': (int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))),
                    'class': name,
                    'confidence': confidence,
                    'distance': distance,
                    'threat': threat,
                    'center': (int(round(cx)), int(round(cy))),
                    'in_lane': in_lane,
                    'lane_check': lane_check,
                    'side': 'left' if cx < w / 2.0 else 'right',
                    'relative_x': (cx - w / 2.0) / (w / 2.0),
                    'relative_y': 1.0 - (cy / h),
                })

        detections.sort(key=lambda d: d['distance'])
        return detections


    def draw(self, frame: np.ndarray, dets: list[dict]) -> np.ndarray:
        vis = frame.copy()

        for detection in dets:
            x1, y1, x2, y2 = detection['bbox']

            threat = detection['threat']
            in_lane = detection['in_lane']

            if threat == 'DANGER':
                color = (0, 0, 255)
            elif threat == 'WARNING':
                color = (0, 165, 255)
            elif in_lane:
                color = (255, 200, 0)
            else:
                color = (0, 255, 0)

            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

            lane_label = 'SAME LANE' if in_lane else 'OTHER LANE'
            label = (
                f"{detection['class']} "
                f"{detection['distance']:.1f}m "
                f"{lane_label}"
            )

            (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            label_y = max(y1, text_height + 6)
            cv2.rectangle(vis, (x1, label_y - text_height - 6), (x1 + text_width + 4, label_y), color, -1)
            cv2.putText(vis, label, (x1 + 2, label_y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        return vis
 
 