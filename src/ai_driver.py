
import math
import carla
import numpy as np

from src.road_analyzer import RoadAnalyzer
from src.overtaking_planner import OvertakingPlanner
from src.lane_change_controller import LaneChangeController


class AIDriver:
    VEHICLE_CLASSES = {'car', 'truck', 'bus', 'motorcycle', 'motorbike', 'bicycle', 'bike'}

    def __init__(self, vehicle: carla.Vehicle, carla_map: carla.Map, target_speed: float = 35.0, camera=None, fps: float = 20.0):
        self.vehicle = vehicle
        self.map = carla_map
        self.camera = camera
        self.fps = max(1.0, float(fps))          # FPS mô phỏng (synchronous mode: 1 frame = 1/fps giây)
        self.dt = 1.0 / self.fps
        self.ego_lane_projection_range = 60.0   # m, tầm chiếu mép làn lên ảnh
        self.target_speed = max(0.0, float(target_speed))
        self.speed = 0.0
        self.log = []

        self.steer_kp = 1.2
        self.prev_steer = 0.0
        self.waypoint_lookahead = 8.0

        self.emergency_deceleration = 6.0
        self.emergency_safety_margin = 4.0
        self.reaction_time = 0.8
        self.caution_multiplier = 1.5
        self.danger_multiplier = 1.8

        self.follow_time_gap = 1.2
        self.minimum_follow_distance = 5.0

        # Điều khiển ga theo tốc độ (Sửa H): ga cố định 0.25–0.35 trong CARLA chỉ giữ được ~22–25 km/h
        self.max_throttle = 0.75
        self.throttle_feedforward = 0.30         # mức ga nền
        self.speed_kp = 0.05                     # ga / (km/h sai lệch)
        self.speed_ki = 0.02                     # ga / (km/h·s), tự tìm mức ga giữ tốc độ
        self.speed_integral_limit = 20.0         # km/h·s -> phần tích lũy tối đa ±0.4 ga
        self._speed_integral = 0.0

        self.lane_change_cooldown = self._seconds_to_frames(5.0)
        self.lane_change_cooldown_timer = 0
        # Khoảng trống tối thiểu ở làn kề, tính theo time gap + vận tốc tương đối
        self.lane_change_front_min = 5.0         # m, sàn tối thiểu phía trước
        self.lane_change_front_time_gap = 0.8    # s, front_min = max(8, v_ego * 1.0)
        self.lane_change_rear_min = 5.0          # m, sàn tối thiểu phía sau
        self.lane_change_rear_buffer = 3.0       # m, đệm cộng thêm phía sau
        self.lane_change_rear_closing_time = 2.0 # s, thời gian xe sau tiến lại gần
        self.lane_change_front_ttc_min = 4.0
        self.lane_change_rear_ttc_min = 4.0
        self.lane_traffic_range = 60.0           # m, bỏ qua xe xa hơn khi xét làn

        self.stop_sign_state = 'NONE'
        self.stop_sign_timer = 0
        self.stop_sign_cooldown = 0
        self.stop_sign_last_seen_frame = -1
        self.stop_sign_distance = float('inf')
        self.stop_sign_memory_frames = self._seconds_to_frames(1.5)
        self.stop_sign_estimated_dt = self.dt
        self.stop_sign_stop_frames = self._seconds_to_frames(2.0)
        self.stop_sign_cooldown_frames = self._seconds_to_frames(5.0)

        self.safety_enabled = True
        self.safety_front_margin = 5.0
        self.safety_rear_margin = 7.0
        self.safety_ttc_critical = 1.2
        self.safety_ttc_warning = 2.5
        self.safety_min_gap = 3.0
        self.safety_target_gap = 5.0
        self.safety_brake_min = 0.35
        self.safety_brake_max = 1.0

        self.lane_change_min_speed = 0.0
        self.lane_change_acceleration = 0.35
        self.lane_change_cruise_throttle = 0.20
        self.lane_change_target_front_gap = 2.5
        self.lane_change_target_rear_gap = 3.0
        self.lane_change_target_ttc = 0.8
        self.lane_change_abort_progress = 0.5   # chưa sang quá nửa làn thì được phép hủy
        self.lane_change_junction_clearance = 35.0  # m, không bắt đầu chuyển làn nếu có giao lộ trong khoảng này

        self.rear_warning_distance = 10.0       # m
        self.rear_warning_ttc = 3.0             # s
        self._last_rear_alert = None
        self._last_rear_alert_frame = -1000

        # Lộ trình phía trước + đèn tín hiệu theo vạch dừng (Sửa D)
        self.path_step = 2.0                     # m, bước waypoint của lộ trình
        self.path_lateral_margin = 0.3           # m, đệm ngang khi xét xe nằm trên lộ trình
        self.light_search_range = 50.0           # m, tìm vạch dừng phía trước
        self.light_stop_margin = 1.0             # m, dừng cách vạch
        self.light_brake_start_decel = 1.0       # m/s², bắt đầu phanh khi cần giảm tốc >= mức này
        self.light_hold_distance = 5.0           # m, gần vạch thì luôn phanh / giữ phanh
        self.light_brake_gain = 6.0              # m/s² xấp xỉ ứng với brake = 1.0
        self.yellow_max_decel = 3.0              # m/s², vàng: dừng êm được thì dừng, không thì đi tiếp
        self.light_stop_distance = None
        self._light_stop_cache = None
        self._route_anchor = None

        # Hành lang theo quỹ đạo thật + chế độ giao lộ (Sửa E)
        self.corridor_range = 25.0               # m, tầm lớp hành lang theo quỹ đạo thật
        self.yaw_rate = 0.0                      # rad/s, dương = đang rẽ phải
        self._prev_yaw = None
        self.yaw_rate_smoothing = 0.2            # hệ số làm mượt tốc độ quay (bớt rung do chỉnh lái) (Sửa G)
        self.corridor_min_speed = 3.0            # m/s, chậm hơn thì coi như đi thẳng
        self.junction_lateral_margin = 0.8       # m, đệm ngang rộng hơn trong vùng giao lộ
        self.junction_exit_time = 2.0            # s, sau khi ra khỏi giao lộ vẫn tính là vùng giao lộ
        self.in_junction_zone = False
        self._last_junction_frame = -1000
        self.junction_coast_factor = 2.0         # nhả ga khi xe trước <= 2 x khoảng cách bám xe
        self.junction_pull_away_speed = 1.0      # m/s, xe trước nhanh hơn mức này thì không cần nhả ga

        # Ghi nhớ quyết định ở đèn (Sửa F)
        self._light_ahead_id = None              # id đèn đang xét theo vạch dừng
        self._light_commit_id = None             # đèn đã quyết định đi qua lúc vàng -> chuyển đỏ vẫn đi tiếp
        self._last_matched_light_id = None       # đèn gần nhất đã thấy vạch -> không dùng cách cũ cho đèn này
        self._last_brake_log_action = None       # log [BRAKE] khi bắt đầu phanh mạnh (chẩn đoán)

        self.road_analyzer = RoadAnalyzer(carla_map)
        self.overtaking_planner = OvertakingPlanner()
        self.lane_change_controller = LaneChangeController(vehicle, carla_map)

        self.overtaking_direction = None
        self.last_overtaking_reason = 'NOT_STARTED'
        self.last_lane_change_result = None
        self.last_road_info = None
        self.last_adjacent_traffic = {}

        self._current_frame_num = None
        self._target_lane_traffic_cache = None
        self._target_lane_traffic_cache_frame = None
        self._actor_cache_frame = None
        self._actor_cache = []
        self._waypoint_cache = {}

    @staticmethod
    def _normalize_angle(angle):
        return (angle + math.pi) % (2.0 * math.pi) - math.pi

    def _seconds_to_frames(self, seconds):
        return max(1, int(round(seconds * self.fps)))

    @staticmethod
    def _valid_number(value):
        try:
            return math.isfinite(float(value))
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _safe_distance(detection, default=float('inf')):
        if not isinstance(detection, dict):
            return default
        try:
            value = float(detection.get('distance', default))
            return value if math.isfinite(value) and value >= 0.0 else default
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _get_detection_class(detection):
        return str(detection.get('class', '')).lower().strip() if isinstance(detection, dict) else ''

    @staticmethod
    def _is_vehicle_detection(detection):
        return AIDriver._get_detection_class(detection) in AIDriver.VEHICLE_CLASSES

    @staticmethod
    def _metadata_lane_value(detection):
        """Đọc cờ phân làn do bộ phát hiện cung cấp; dùng làm fallback."""
        if not isinstance(detection, dict):
            return None
        value = detection.get('in_lane', detection.get('same_lane'))
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return math.isfinite(float(value)) and value != 0
        if isinstance(value, str):
            value = value.strip().lower()
            if value in ('true', '1', 'yes', 'same', 'ego'):
                return True
            if value in ('false', '0', 'no', 'other', 'adjacent'):
                return False
        return None

    def _get_camera_frame_shape(self, lane_data=None):
        """Lấy kích thước ảnh từ camera CARLA; lane_data chỉ là fallback."""
        lane_data = lane_data if isinstance(lane_data, dict) else {}
        if self.camera is not None:
            try:
                width = int(self.camera.attributes.get('image_size_x'))
                height = int(self.camera.attributes.get('image_size_y'))
                if width > 0 and height > 0:
                    return height, width
            except (AttributeError, TypeError, ValueError):
                pass

        for key in ('frame_shape', 'image_shape', 'shape'):
            shape = lane_data.get(key)
            if isinstance(shape, (tuple, list)) and len(shape) >= 2:
                try:
                    height, width = int(shape[0]), int(shape[1])
                    if height > 0 and width > 0:
                        return height, width
                except (TypeError, ValueError):
                    pass

        try:
            width = int(lane_data.get('image_width', 0))
            height = int(lane_data.get('image_height', 0))
            if width > 0 and height > 0:
                return height, width
        except (TypeError, ValueError):
            pass
        return None

    @staticmethod
    def _get_bbox_xyxy(detection, frame_shape=None):
        """Chuẩn hóa bbox về (x1, y1, x2, y2), hỗ trợ pixel và tọa độ chuẩn hóa."""
        if not isinstance(detection, dict):
            return None
        bbox = detection.get('bbox')
        if isinstance(bbox, dict):
            try:
                x1 = bbox.get('x1', bbox.get('left'))
                y1 = bbox.get('y1', bbox.get('top'))
                x2 = bbox.get('x2', bbox.get('right'))
                y2 = bbox.get('y2', bbox.get('bottom'))
                values = [float(x1), float(y1), float(x2), float(y2)]
            except (TypeError, ValueError):
                return None
        else:
            try:
                if hasattr(bbox, 'tolist'):
                    bbox = bbox.tolist()
                if isinstance(bbox, (tuple, list)) and len(bbox) == 4:
                    values = [float(value) for value in bbox]
                else:
                    return None
            except (TypeError, ValueError):
                return None

        if not all(math.isfinite(value) for value in values):
            return None

        x1, y1, x2, y2 = values
        if x2 <= x1 or y2 <= y1:
            return None

        if frame_shape is not None and max(abs(value) for value in values) <= 1.5:
            height, width = frame_shape[:2]
            x1, x2 = x1 * width, x2 * width
            y1, y2 = y1 * height, y2 * height

        return x1, y1, x2, y2

    def _classify_detection_in_ego_lane(self, detection, frame_shape=None, bounds=None):
        """Phân loại xe theo tâm đáy bbox và hai mép làn chiếu từ bản đồ CARLA."""

        if not isinstance(detection, dict):
            return None

        bbox = self._get_bbox_xyxy(detection, frame_shape)

        if bbox is None:
            detection['geometry_reason'] = 'invalid_bbox'
            return None

        if frame_shape is None:
            frame_shape = self._get_camera_frame_shape()

        if frame_shape is None:
            detection['geometry_reason'] = 'missing_frame_shape'
            return None

        if bounds is None:
            bounds = self.get_ego_lane_image_bounds(frame_shape)

        if bounds is None or len(bounds.get('v', [])) < 2:
            detection['geometry_reason'] = 'lane_bounds_unavailable'
            return None

        height, width = frame_shape[:2]
        x1, y1, x2, y2 = bbox

        center_u = 0.5 * (x1 + x2)
        bottom_v = y2

        if not (0.0 <= center_u < width and 0.0 <= bottom_v < height):
            detection['geometry_reason'] = 'bbox_outside_image'
            return None

        rows = bounds['v']

        if bottom_v < float(np.min(rows)) or bottom_v > float(np.max(rows)):
            detection['geometry_reason'] = 'bbox_bottom_outside_lane_projection'
            return None

        left_u = float(np.interp(bottom_v, rows, bounds['left_u']))
        right_u = float(np.interp(bottom_v, rows, bounds['right_u']))

        if not math.isfinite(left_u) or not math.isfinite(right_u) or right_u <= left_u:
            detection['geometry_reason'] = 'invalid_lane_boundaries'
            return None

        margin = max(2.0, (right_u - left_u) * 0.04)

        result = left_u + margin <= center_u <= right_u - margin

        detection['geometry_reason'] = 'geometry_checked'
        detection['geometry_center_u'] = round(center_u, 2)
        detection['geometry_bottom_v'] = round(bottom_v, 2)
        detection['geometry_left_u'] = round(left_u, 2)
        detection['geometry_right_u'] = round(right_u, 2)

        return result


    def _is_in_ego_lane(self, detection, frame_shape=None, bounds=None):
        geometric_result = self._classify_detection_in_ego_lane( detection, frame_shape, bounds)

        if not isinstance(detection, dict):
            return False

        if geometric_result is True:
            detection['lane_check'] = 'camera_geometry_same'
            return True

        if geometric_result is False:
            detection['lane_check'] = 'camera_geometry_other'
            return False

        detection['lane_check'] = 'geometry_unavailable_reject'
        return False


    @staticmethod
    def _empty_traffic():
        return {
            'observed': False,
            'front_distance': None,
            'rear_distance': None,
            'front_speed': None,
            'rear_speed': None,
            'front_relative_speed': None,
            'rear_relative_speed': None,
            'front_ttc': None,
            'rear_ttc': None
        }

    @staticmethod
    def _get_ttc(distance, closing_speed):
        if distance is None or closing_speed is None:
            return None
        if closing_speed <= 0.1:
            return float('inf')
        return max(0.0, distance / closing_speed)

    def _get_actor_list(self):
        if self._actor_cache_frame == self._current_frame_num:
            return self._actor_cache
        try:
            self._actor_cache = list(self.vehicle.get_world().get_actors().filter('vehicle.*'))
        except (RuntimeError, AttributeError):
            self._actor_cache = []
        self._actor_cache_frame = self._current_frame_num
        self._waypoint_cache = {}
        return self._actor_cache

    def _get_actor_waypoint(self, actor):
        if actor.id in self._waypoint_cache:
            return self._waypoint_cache[actor.id]
        try:
            waypoint = self.map.get_waypoint( actor.get_location(), project_to_road=True, lane_type=carla.LaneType.Driving)
        except (RuntimeError, AttributeError, TypeError):
            waypoint = None
        self._waypoint_cache[actor.id] = waypoint
        return waypoint

    def _get_actor_half_length(self, actor, direction):
        try:
            transform = actor.get_transform()
            forward = transform.get_forward_vector()
            right = transform.get_right_vector()
            extent = actor.bounding_box.extent

            forward_projection = abs(forward.x * direction.x + forward.y * direction.y + forward.z * direction.z)
            right_projection = abs(right.x * direction.x + right.y * direction.y + right.z * direction.z)

            return extent.x * forward_projection + extent.y * right_projection
        except (RuntimeError, AttributeError, TypeError):
            return 2.5

    def _get_actor_lateral_extent(self, actor, lane_right):
        try:
            transform = actor.get_transform()
            forward = transform.get_forward_vector()
            right = transform.get_right_vector()
            extent = actor.bounding_box.extent

            forward_projection = abs( forward.x * lane_right.x + forward.y * lane_right.y + forward.z * lane_right.z)
            right_projection = abs( right.x * lane_right.x + right.y * lane_right.y + right.z * lane_right.z)

            return (extent.x * forward_projection + extent.y * right_projection)
        except (RuntimeError, AttributeError, TypeError):
            return 1.0

    def _actor_overlaps_lane(self, actor, waypoint, margin=0.2):
        try:
            actor_location = actor.get_location()
            lane_location = waypoint.transform.location
            lane_right = waypoint.transform.get_right_vector()

            dx = actor_location.x - lane_location.x
            dy = actor_location.y - lane_location.y
            dz = actor_location.z - lane_location.z

            lateral_distance = abs(dx * lane_right.x + dy * lane_right.y + dz * lane_right.z)

            actor_extent = self._get_actor_lateral_extent(actor, lane_right)
            lane_half_width = waypoint.lane_width * 0.5

            return lateral_distance <= lane_half_width + actor_extent + margin

        except (RuntimeError, AttributeError, TypeError, ValueError):
            return True

    def _actor_overlaps_ego_lane(self, actor, ego_waypoint, margin=0.15):
        if ego_waypoint is None:
            return False
        try:
            actor_location = actor.get_location()
            lane_location = ego_waypoint.transform.location
            lane_right = ego_waypoint.transform.get_right_vector()
            dx = actor_location.x - lane_location.x
            dy = actor_location.y - lane_location.y
            dz = actor_location.z - lane_location.z
            lateral_distance = abs(dx * lane_right.x + dy * lane_right.y + dz * lane_right.z)
            actor_extent = self._get_actor_lateral_extent(actor, lane_right)
            lane_half_width = max(0.0, float(ego_waypoint.lane_width) * 0.5)
            return lateral_distance <= lane_half_width + actor_extent + margin
        except (RuntimeError, AttributeError, TypeError, ValueError):
            return False

    def _get_vehicle_gap(self, actor, direction, longitudinal_distance):
        ego_half = self._get_actor_half_length(self.vehicle, direction)
        actor_half = self._get_actor_half_length(actor, direction)
        return max(0.0, abs(longitudinal_distance) - ego_half - actor_half)

    def _get_emergency_braking_distance(self):
        speed_ms = max(0.0, self.speed / 3.6)
        return (
            speed_ms * self.reaction_time +
            speed_ms ** 2 / (2.0 * max(self.emergency_deceleration, 0.1)) +
            self.emergency_safety_margin
        )

    def _get_caution_distance(self):
        return self._get_emergency_braking_distance() * self.caution_multiplier

    def _get_following_distance(self):
        return max(self.minimum_follow_distance, self.speed / 3.6 * self.follow_time_gap)

    def _speed_throttle(self, target_kmh):
        """Ga theo sai lệch tốc độ (PI): xa mục tiêu đạp mạnh, gần mục tiêu tự giảm."""
        error = target_kmh - self.speed                      # km/h
        throttle = self.throttle_feedforward + self.speed_kp * error + self.speed_ki * self._speed_integral
        if 0.0 < throttle < self.max_throttle:               # chỉ tích lũy khi chưa bão hòa (chống vọt)
            self._speed_integral = float(np.clip(self._speed_integral + error * self.dt, -self.speed_integral_limit, self.speed_integral_limit))
        return float(np.clip(throttle, 0.0, self.max_throttle))

    def _get_current_waypoint(self):
        try:
            return self.map.get_waypoint(self.vehicle.get_location(), project_to_road=True, lane_type=carla.LaneType.Driving)
        except (RuntimeError, AttributeError, TypeError):
            return None

    def _get_ego_path(self, max_distance):
        waypoint = self._get_current_waypoint()
        if waypoint is None:
            return []
        extra = 0.0
        if not waypoint.is_junction:
            self._route_anchor = waypoint
        elif self._route_anchor is not None:
            extra = self._route_anchor.transform.location.distance(self.vehicle.get_location())
            if extra < max_distance:
                waypoint = self._route_anchor
            else:
                extra = 0.0
        path = []
        s = 0.0
        while waypoint is not None and s <= max_distance + extra:
            path.append((s, waypoint))
            waypoint = self._select_next_waypoint(waypoint, self.path_step)
            s += self.path_step
        return path

    def _locate_on_path(self, path, location):
        """Chiếu một điểm lên lộ trình -> (s, lệch ngang, waypoint), None nếu nằm ngoài lộ trình."""
        best, best_d = None, float('inf')
        for s, wp in path:
            d = wp.transform.location.distance(location)
            if d < best_d:
                best, best_d = (s, wp), d
        if best is None:
            return None
        s, wp = best
        origin = wp.transform.location
        forward = wp.transform.get_forward_vector()
        right = wp.transform.get_right_vector()
        dx, dy, dz = location.x - origin.x, location.y - origin.y, location.z - origin.z
        along = dx * forward.x + dy * forward.y + dz * forward.z
        if abs(along) > self.path_step + 0.5:      # trước điểm đầu / sau điểm cuối lộ trình
            return None
        lateral = abs(dx * right.x + dy * right.y + dz * right.z)
        return s + along, lateral, wp

    def _select_next_waypoint(self, waypoint, distance):
        if waypoint is None:
            return None
        try:
            candidates = waypoint.next(distance)
            if not candidates:
                return None

            forward = self.vehicle.get_transform().get_forward_vector()
            best_waypoint = None
            best_score = -float('inf')

            for candidate in candidates:
                if candidate.lane_type != carla.LaneType.Driving:
                    continue

                candidate_forward = candidate.transform.get_forward_vector()
                dot = forward.x * candidate_forward.x + forward.y * candidate_forward.y

                if dot < 0.0:
                    continue

                score = (dot + (0.3 if candidate.road_id == waypoint.road_id else 0.0) + (0.5 if candidate.lane_id == waypoint.lane_id else 0.0))

                if score > best_score:
                    best_score = score
                    best_waypoint = candidate

            return best_waypoint
        except (RuntimeError, AttributeError, TypeError):
            return None

    def _get_waypoint_steer(self):
        transform = self.vehicle.get_transform()
        current_wp = self._get_current_waypoint()

        if current_wp is None:
            return 0.0, False

        target_wp = None

        if self.lane_change_controller.state == 'LANE_FOLLOW':
            try:
                target_wp = self.lane_change_controller.get_follow_waypoint(self.waypoint_lookahead)
            except (AttributeError, RuntimeError, TypeError):
                target_wp = None

        if target_wp is None:
            target_wp = self._select_next_waypoint(current_wp, self.waypoint_lookahead)

        if target_wp is None:
            return 0.0, False

        location = transform.location
        target = target_wp.transform.location
        target_angle = math.atan2(target.y - location.y, target.x - location.x)
        forward = transform.get_forward_vector()
        forward_angle = math.atan2(forward.y, forward.x)
        angle_diff = self._normalize_angle(target_angle - forward_angle)
        steer = float(np.clip(self.steer_kp * angle_diff, -1.0, 1.0))

        return steer, current_wp.lane_type == carla.LaneType.Driving

    def _check_traffic_light(self):
        try:
            if not self.vehicle.is_at_traffic_light():
                return 'UNKNOWN'

            light = self.vehicle.get_traffic_light()

            if light is None:
                return 'UNKNOWN'

            state = light.get_state()

            if state == carla.TrafficLightState.Red:
                return 'RED'
            if state == carla.TrafficLightState.Yellow:
                return 'YELLOW'
            if state == carla.TrafficLightState.Green:
                return 'GREEN'

        except (RuntimeError, AttributeError):
            return 'UNKNOWN'

        return 'UNKNOWN'

    def _get_fallback_light_state(self, current_wp):
        if current_wp is not None and current_wp.is_junction:
            return 'UNKNOWN'
        try:
            light = self.vehicle.get_traffic_light()
            if light is not None and self._last_matched_light_id is not None and light.id == self._last_matched_light_id:
                return 'UNKNOWN'
        except (RuntimeError, AttributeError):
            pass
        return self._check_traffic_light()

    def _get_light_stops(self):
        if self._light_stop_cache is None:
            self._light_stop_cache = []
            try:
                for light in self.vehicle.get_world().get_actors().filter('traffic.traffic_light'):
                    for stop_wp in light.get_stop_waypoints():
                        self._light_stop_cache.append((light, stop_wp))
            except (RuntimeError, AttributeError):
                pass
        return self._light_stop_cache

    def _get_traffic_light_ahead(self, path):
        ego_location = self.vehicle.get_location()
        ego_pos = self._locate_on_path(path, ego_location)
        if ego_pos is None:
            return None, None
        ego_s, _, ego_wp = ego_pos
        front_half = self._get_actor_half_length(self.vehicle, ego_wp.transform.get_forward_vector())

        best = None
        for light, stop_wp in self._get_light_stops():
            try:
                stop_location = stop_wp.transform.location
                if stop_location.distance(ego_location) > self.light_search_range + 10.0:
                    continue
                pos = self._locate_on_path(path, stop_location)
                if pos is None or pos[1] > stop_wp.lane_width * 0.5:
                    continue                       # vạch của làn khác
                stop_forward = stop_wp.transform.get_forward_vector()
                path_forward = pos[2].transform.get_forward_vector()
                if stop_forward.x * path_forward.x + stop_forward.y * path_forward.y < 0.7:
                    continue                       # vạch của chiều khác
                distance = pos[0] - ego_s - front_half
                if distance < -2.0 or distance > self.light_search_range:
                    continue                       # đã qua hẳn vạch / còn quá xa
                if best is None or distance < best[1]:
                    best = (light, distance)
            except (RuntimeError, AttributeError, TypeError):
                continue

        if best is None:
            self._light_ahead_id = None
            return None, None
        self._light_ahead_id = getattr(best[0], 'id', None)
        self._last_matched_light_id = self._light_ahead_id
        try:
            state = best[0].get_state()
        except RuntimeError:
            return None, None
        names = {
            carla.TrafficLightState.Red: 'RED',
            carla.TrafficLightState.Yellow: 'YELLOW',
            carla.TrafficLightState.Green: 'GREEN',
        }
        return names.get(state, 'UNKNOWN'), best[1]

    def _get_light_command(self, light_state):
        """Phanh theo khoảng cách tới vạch: a_cần = v² / 2d. None = không cần phản ứng."""
        if light_state not in ('RED', 'YELLOW'):
            return None
        distance = self.light_stop_distance
        if distance is None:                       # không biết vạch dừng -> cách cũ
            if light_state == 'RED':
                return 0.0, 1.0, 'STOP — RED LIGHT', 'Red traffic light — stopping'
            return 0.0, 0.4, 'SLOW — YELLOW', 'Yellow light — slowing down'

        speed = max(0.0, self.speed / 3.6)
        gap = distance - self.light_stop_margin
        required = speed ** 2 / (2.0 * max(gap, 0.5))
        label = 'STOP — RED LIGHT' if light_state == 'RED' else 'SLOW — YELLOW'

        light_id = self._light_ahead_id
        if self._light_commit_id is not None and self._light_commit_id != light_id:
            self._light_commit_id = None
        if self._light_commit_id is not None and self._light_commit_id == light_id:
            if speed < 1.0 and distance > 0.0:
                self._light_commit_id = None       # đã phải dừng trước vạch (vd kẹt xe) -> chờ đèn như bình thường
            else:
                return None                        # đã quyết định đi qua từ lúc vàng -> không dừng giữa giao lộ

        if light_state == 'YELLOW' and (gap <= 0.5 or required > self.yellow_max_decel):
            self._light_commit_id = light_id
            return None                           # quá gần vạch, dừng gắt nguy hiểm hơn -> đi tiếp
        if gap <= self.light_hold_distance:
            brake = 1.0 if speed < 1.0 or gap <= 0.5 else float(np.clip(required / self.light_brake_gain, 0.4, 1.0))
            return 0.0, brake, label, f'{light_state} light — stop line in {max(gap, 0.0):.1f}m'
        if required < self.light_brake_start_decel:
            return None                            # còn xa vạch -> chạy bình thường
        brake = float(np.clip(required / self.light_brake_gain, 0.15, 1.0))
        return 0.0, brake, label, f'{light_state} light — stop line in {gap:.1f}m'

    def get_ego_lane_image_bounds(self, frame_shape):
        """Chiếu 2 mép làn hiện tại (từ bản đồ CARLA) lên ảnh camera.
        Trả về {'v', 'left_u', 'right_u'} (sắp theo v tăng dần) hoặc None."""
        if self.camera is None:
            return None
        try:
            h, w = frame_shape[:2]
            fov = float(self.camera.attributes.get('fov', 100.0))
            focal = (w / 2.0) / math.tan(math.radians(fov / 2.0))
            world_to_camera = np.array(self.camera.get_transform().get_inverse_matrix())

            rows = []
            for _, waypoint in self._get_ego_path(self.ego_lane_projection_range):
                center = waypoint.transform.location
                right = waypoint.transform.get_right_vector()
                half = waypoint.lane_width * 0.5
                edges = []
                for sign in (-1.0, 1.0):
                    point = np.array([center.x + sign * right.x * half,
                                      center.y + sign * right.y * half,
                                      center.z + sign * right.z * half, 1.0])
                    x, y, z, _ = world_to_camera @ point      # camera UE: x trước, y phải, z lên
                    if x < 1.0:
                        break
                    edges.append((w / 2.0 + focal * y / x, h / 2.0 - focal * z / x))
                if len(edges) == 2:
                    (lu, lv), (ru, rv) = edges
                    rows.append(((lv + rv) / 2.0, lu, ru))

            if len(rows) < 3:
                return None
            rows.sort(key=lambda r: r[0])
            return {
                'v': np.array([r[0] for r in rows]),
                'left_u': np.array([min(r[1], r[2]) for r in rows]),
                'right_u': np.array([max(r[1], r[2]) for r in rows]),
            }
        except (RuntimeError, AttributeError, TypeError, ValueError):
            return None

    def _get_lane_traffic(self, target_wp):
        result = self._empty_traffic()
        result['observed'] = target_wp is not None

        if target_wp is None:
            return result

        ego_location = self.vehicle.get_location()
        lane_forward = target_wp.transform.get_forward_vector()
        ego_velocity = self.vehicle.get_velocity()

        ego_speed = (ego_velocity.x * lane_forward.x + ego_velocity.y * lane_forward.y + ego_velocity.z * lane_forward.z)

        for actor in self._get_actor_list():
            try:
                if actor.id == self.vehicle.id or not actor.is_alive:
                    continue

                actor_location = actor.get_location()

                if actor_location.distance(ego_location) > self.lane_traffic_range:
                    continue

                actor_wp = self._get_actor_waypoint(actor)

                if (actor_wp is None or actor_wp.road_id != target_wp.road_id or actor_wp.lane_id != target_wp.lane_id):
                    continue

                if not self._actor_overlaps_ego_lane(actor, target_wp, margin=0.0):
                    continue

                actor_forward = actor_wp.transform.get_forward_vector()

                direction_dot = (lane_forward.x * actor_forward.x + lane_forward.y * actor_forward.y + lane_forward.z * actor_forward.z)

                if direction_dot < 0.8:
                    continue

                dx = actor_location.x - ego_location.x
                dy = actor_location.y - ego_location.y
                dz = actor_location.z - ego_location.z

                longitudinal = (dx * lane_forward.x + dy * lane_forward.y + dz * lane_forward.z)

                gap = self._get_vehicle_gap(actor, lane_forward, longitudinal)

                actor_velocity = actor.get_velocity()

                actor_speed = (actor_velocity.x * lane_forward.x + actor_velocity.y * lane_forward.y + actor_velocity.z * lane_forward.z)

                if longitudinal > 0.0:
                    if result['front_distance'] is None or gap < result['front_distance']:
                        closing = ego_speed - actor_speed

                        result.update({
                            'front_distance': float(gap),
                            'front_speed': float(actor_speed),
                            'front_relative_speed': float(closing),
                            'front_ttc': self._get_ttc(gap, closing)
                        })

                else:
                    if result['rear_distance'] is None or gap < result['rear_distance']:
                        closing = actor_speed - ego_speed

                        result.update({
                            'rear_distance': float(gap),
                            'rear_speed': float(actor_speed),
                            'rear_relative_speed': float(closing),
                            'rear_ttc': self._get_ttc(gap, closing)
                        })

            except (RuntimeError, AttributeError, TypeError, ValueError):
                continue

        return result

    def _get_adjacent_traffic(self, road_info):
        result = {
            'left': self._empty_traffic(),
            'right': self._empty_traffic()
        }

        if not isinstance(road_info, dict):
            return result

        # for side in ('left', 'right'):
            # result[side] = self._get_lane_traffic(road_info.get(side + '_lane'))
        for side in ('left', 'right'):
            result[side] = self._get_lane_traffic(road_info.get(side + '_lane'))
            traffic = result[side]

            if traffic['rear_distance'] is not None:
                """
                print(
                    f"[REAR DETECTED] Lane={side.upper()} | "
                    f"Distance={traffic['rear_distance']:.1f}m | "
                    f"Speed={traffic['rear_speed'] * 3.6:.1f}km/h | "
                    f"Closing={traffic['rear_relative_speed'] * 3.6:.1f}km/h | "
                    f"TTC={traffic['rear_ttc']:.2f}s"
                )
                """

        return result

    def _get_current_lane_traffic(self, road_info, ego_path=None):
        if not isinstance(road_info, dict):
            return self._empty_traffic()

        current_wp = road_info.get('current_waypoint') or self._get_current_waypoint()
        traffic = self._get_lane_traffic(current_wp)
        traffic['front_source'] = 'lane' if traffic['front_distance'] is not None else None
        
        # Lớp bổ sung: theo lộ trình bản đồ (xuyên giao lộ) và theo quỹ đạo thật của xe (không cần bản đồ)
        for source, front in (
            ('path', self._get_path_front_traffic(ego_path or [])),
            ('corridor', self._get_corridor_front_traffic()),
        ):
            if front is not None and (
                traffic['front_distance'] is None or front['front_distance'] < traffic['front_distance']
            ):
                traffic.update(front)
                traffic['front_source'] = source
                traffic['observed'] = True
        return traffic
        """
        path_front = self._get_path_front_traffic(ego_path or [])
        corridor_front = self._get_corridor_front_traffic()

        if self.in_junction_zone:
            # Trong giao lộ: ưu tiên quỹ đạo thực tế
            candidates = [('corridor', corridor_front), ('path', path_front)]
        else:
            candidates = [('path', path_front), ('corridor', corridor_front)]

        for source, front in candidates:
            if front is not None and (traffic['front_distance'] is None or front['front_distance'] < traffic['front_distance']):
                traffic.update(front)
                traffic['front_source'] = source
                traffic['observed'] = True
        return traffic
        """

    def _get_path_front_traffic(self, path):
        """Xe gần nhất phía trước nằm trên lộ trình của ego (kể cả trong / sau giao lộ)."""
        ego_location = self.vehicle.get_location()
        ego_pos = self._locate_on_path(path, ego_location)
        if ego_pos is None:
            return None
        ego_s, _, ego_wp = ego_pos
        ego_forward = ego_wp.transform.get_forward_vector()
        v = self.vehicle.get_velocity()
        ego_speed = v.x * ego_forward.x + v.y * ego_forward.y + v.z * ego_forward.z
        ego_half_length = self._get_actor_half_length(self.vehicle, ego_forward)
        try:
            ego_half_width = self.vehicle.bounding_box.extent.y
        except (RuntimeError, AttributeError):
            ego_half_width = 1.0
        ego_wp = self._get_current_waypoint()

        best = None
        for actor in self._get_actor_list():
            try:
                if actor.id == self.vehicle.id or not actor.is_alive:
                    continue
                location = actor.get_location()
                if location.distance(ego_location) > self.lane_traffic_range:
                    continue
                actor_wp = self._get_actor_waypoint(actor)
                if (ego_wp is not None and actor_wp is not None and
                        not ego_wp.is_junction and not actor_wp.is_junction):
                    if actor_wp.road_id == ego_wp.road_id and actor_wp.lane_id != ego_wp.lane_id:
                        continue                   # làn khác theo bản đồ
                pos = self._locate_on_path(path, location)
                if pos is None or pos[0] <= ego_s:
                    continue
                s, lateral, wp = pos
                if (ego_wp is not None and actor_wp is not None and
                        not ego_wp.is_junction and not actor_wp.is_junction and
                        not self._actor_overlaps_ego_lane(actor, wp, margin=0.0)):
                    continue                   # thân xe không chạm hành lang làn ego
                forward = wp.transform.get_forward_vector()
                right = wp.transform.get_right_vector()
                actor_forward = actor.get_transform().get_forward_vector()
                if actor_forward.x * forward.x + actor_forward.y * forward.y < 0.5:
                    continue                       # ngược chiều / cắt ngang
                if lateral > ego_half_width + self._get_actor_lateral_extent(actor, right) + self.path_lateral_margin:
                    continue                       # ở làn bên cạnh
                gap = max(0.0, s - ego_s - ego_half_length - self._get_actor_half_length(actor, forward))
                if best is not None and gap >= best['front_distance']:
                    continue
                av = actor.get_velocity()
                actor_speed = av.x * forward.x + av.y * forward.y + av.z * forward.z
                closing = ego_speed - actor_speed
                best = {
                    'front_distance': float(gap),
                    'front_speed': float(actor_speed),
                    'front_relative_speed': float(closing),
                    'front_ttc': self._get_ttc(gap, closing),
                }
            except (RuntimeError, AttributeError, TypeError, ValueError):
                continue
        return best

    def _get_corridor_front_traffic(self):
        if not self.in_junction_zone:
            return None          # ngoài giao lộ: lớp theo làn + lộ trình (bản đồ) đã đủ, hành lang dễ bắt nhầm xe làn bên
        try:
            transform = self.vehicle.get_transform()
            origin = transform.location
            forward = transform.get_forward_vector()
            right = transform.get_right_vector()
            extent = self.vehicle.bounding_box.extent
        except (RuntimeError, AttributeError):
            return None
        v = self.vehicle.get_velocity()
        ego_speed = v.x * forward.x + v.y * forward.y
        curvature = self.yaw_rate / ego_speed if ego_speed > self.corridor_min_speed else 0.0
        curvature = float(np.clip(curvature, -0.1, 0.1))     # bán kính tối thiểu 10 m
        margin = self.junction_lateral_margin if self.in_junction_zone else self.path_lateral_margin
        ego_wp = self._get_current_waypoint()

        best = None
        for actor in self._get_actor_list():
            try:
                if actor.id == self.vehicle.id or not actor.is_alive:
                    continue
                location = actor.get_location()
                dx, dy = location.x - origin.x, location.y - origin.y
                x = dx * forward.x + dy * forward.y           # dọc theo hướng xe
                if x <= 0.0 or x > self.corridor_range:
                    continue
                actor_wp = self._get_actor_waypoint(actor)
                if (ego_wp is not None and actor_wp is not None and
                        not ego_wp.is_junction and not actor_wp.is_junction):
                    if actor_wp.road_id == ego_wp.road_id and actor_wp.lane_id != ego_wp.lane_id:
                        continue                              # làn khác theo bản đồ
                    if not self._actor_overlaps_ego_lane(actor, ego_wp, margin=0.15):
                        continue                              # không lấn vào footprint làn ego
                y = dx * right.x + dy * right.y               # ngang, dương = bên phải
                theta = curvature * x                         # hướng của cung tại điểm đó
                c, s = math.cos(theta), math.sin(theta)
                path_forward = carla.Vector3D(forward.x * c + right.x * s, forward.y * c + right.y * s, 0.0)
                path_right = carla.Vector3D(right.x * c - forward.x * s, right.y * c - forward.y * s, 0.0)
                actor_forward = actor.get_transform().get_forward_vector()
                if actor_forward.x * path_forward.x + actor_forward.y * path_forward.y < 0.5:
                    continue                                  # ngược chiều / cắt ngang
                lateral = abs(y - curvature * x * x / 2.0)
                if lateral > extent.y + self._get_actor_lateral_extent(actor, path_right) + margin:
                    continue                                  # không nằm trên cung xe sắp chạy
                gap = max(0.0, x - extent.x - self._get_actor_half_length(actor, path_forward))
                if best is not None and gap >= best['front_distance']:
                    continue
                av = actor.get_velocity()
                actor_speed = av.x * path_forward.x + av.y * path_forward.y
                closing = ego_speed - actor_speed
                best = {
                    'front_distance': float(gap),
                    'front_speed': float(actor_speed),
                    'front_relative_speed': float(closing),
                    'front_ttc': self._get_ttc(gap, closing),
                }
            except (RuntimeError, AttributeError, TypeError, ValueError):
                continue
        return best

    def _is_adjacent_lane_safe(self, side, adjacent_traffic):
        if side not in ('left', 'right') or not isinstance(adjacent_traffic, dict):
            return False

        traffic = adjacent_traffic.get(side)

        if not isinstance(traffic, dict) or not traffic.get('observed', False):
            return False

        ego_speed = max(0.0, self.speed / 3.6)
        rear_closing = max(0.0, traffic.get('rear_relative_speed') or 0.0)  # v_rear - v_ego

        front_min = max(self.lane_change_front_min, ego_speed * self.lane_change_front_time_gap)
        rear_min = max(self.lane_change_rear_min, rear_closing * self.lane_change_rear_closing_time + self.lane_change_rear_buffer)

        front_distance = traffic.get('front_distance')
        rear_distance = traffic.get('rear_distance')
        front_ttc = traffic.get('front_ttc')
        rear_ttc = traffic.get('rear_ttc')

        if front_distance is not None and front_distance < front_min:
            return False
        if rear_distance is not None and rear_distance < rear_min:
            return False
        if front_ttc is not None and front_ttc < self.lane_change_front_ttc_min:
            return False
        if rear_ttc is not None and rear_ttc < self.lane_change_rear_ttc_min:
            return False

        return True

    def _get_target_lane_traffic(self):
        if (self._target_lane_traffic_cache_frame == self._current_frame_num and
            self._target_lane_traffic_cache is not None):
            return self._target_lane_traffic_cache

        controller = self.lane_change_controller
        target_path = getattr(controller, 'target_path', None)

        if not target_path:
            result = self._empty_traffic()
        else:
            index = min(max(int(getattr(controller, 'progress_index', 0)), 0), len(target_path) - 1)
            target_wp = target_path[index]
            result = self._get_lane_traffic(target_wp)

        self._target_lane_traffic_cache = result
        self._target_lane_traffic_cache_frame = self._current_frame_num

        return result

    def _get_target_lane_threat(self):
        """Trả về 'FRONT', 'REAR' hoặc None cho làn đích."""
        traffic = self._get_target_lane_traffic()

        if not traffic.get('observed', False):
            return None

        front_distance = traffic.get('front_distance')
        front_ttc = traffic.get('front_ttc')
        rear_ttc = traffic.get('rear_ttc')

        if front_distance is not None and front_distance < self.lane_change_target_front_gap:
            return 'FRONT'
        if front_ttc is not None and front_ttc < self.lane_change_target_ttc:
            return 'FRONT'
        if rear_ttc is not None and rear_ttc < self.lane_change_target_ttc:
            return 'REAR'

        return None

    def _handle_target_lane_threat(self, threat):
        controller = self.lane_change_controller
        can_abort = (controller.state == 'LANE_CHANGE' and controller.get_lateral_progress() < self.lane_change_abort_progress)

        if can_abort and controller.abort():
            self.last_overtaking_reason = 'LANE_CHANGE_ABORTED'
            self._target_lane_traffic_cache = None
            self._target_lane_traffic_cache_frame = None

            if threat == 'REAR':
                return 0.15, 0.0, 'OVERTAKING — ABORT', 'Vehicle closing from behind — returning to original lane'
            return 0.0, 0.3, 'OVERTAKING — ABORT', 'Obstacle in target lane — returning to original lane'

        if threat == 'REAR':
            return 0.45, 0.0, 'OVERTAKING — COMPLETE', 'Vehicle closing from behind — completing lane change'

        return 0.0, 1.0, 'OVERTAKING — TARGET LANE EMERGENCY', 'Critical collision risk ahead in target lane'

    def _analyze_overtaking(self, detections):
        try:
            road_info = self.road_analyzer.analyze(self.vehicle.get_location())
        except (RuntimeError, AttributeError, TypeError):
            road_info = None

        if road_info is None:
            return {
                'road_info': None,
                'adjacent_traffic': {
                    'left': self._empty_traffic(),
                    'right': self._empty_traffic()
                },
                'decision': {
                    'should_overtake': False,
                    'direction': None,
                    'target_lane': None,
                    'reason': 'ROAD_INFORMATION_UNAVAILABLE'
                }
            }

        adjacent_traffic = self._get_adjacent_traffic(road_info)

        try:
            decision = self.overtaking_planner.plan(
                road_info,
                detections,
                adjacent_traffic,
                ego_speed=self.speed,
                target_speed=self.target_speed,
                detections_are_same_lane=True
            )
        except (RuntimeError, AttributeError, TypeError, ValueError):
            decision = None

        if not isinstance(decision, dict):
            decision = {
                'should_overtake': False,
                'direction': None,
                'target_lane': None,
                'reason': 'INVALID_OVERTAKING_DECISION'
            }

        return {
            'road_info': road_info,
            'adjacent_traffic': adjacent_traffic,
            'decision': decision
        }

    def _junction_ahead(self, distance):
        """True nếu trong `distance` m phía trước có giao lộ (hoặc đường kết thúc)."""
        waypoint = self._get_current_waypoint()
        travelled = 0.0
        while waypoint is not None and travelled < distance:
            if waypoint.is_junction:
                return True
            waypoint = self._select_next_waypoint(waypoint, 2.0)
            travelled += 2.0
        return waypoint is None

    def _abort_lane_change_for_stop(self):
        """Đèn đỏ / biển dừng khi đang chuyển làn: chưa sang nửa làn thì quay về làn cũ."""
        controller = self.lane_change_controller
        if (
            controller.state == 'LANE_CHANGE' and
            controller.get_lateral_progress() < self.lane_change_abort_progress and
            controller.abort()
        ):
            self.last_overtaking_reason = 'LANE_CHANGE_ABORTED_FOR_STOP'
            self._target_lane_traffic_cache = None
            self._target_lane_traffic_cache_frame = None

    """
    def _start_overtaking(self, decision, adjacent_traffic):
        controller = self.lane_change_controller

        if controller.active or self.lane_change_cooldown_timer > 0:
            return False
        if self.speed < self.lane_change_min_speed:
            return False
        if not isinstance(decision, dict) or not decision.get('should_overtake', False):
            return False

        target_lane = decision.get('target_lane')
        direction = decision.get('direction')

        if target_lane is None or direction not in ('left', 'right'):
            return False
        if not self._is_adjacent_lane_safe(direction, adjacent_traffic):
            return False
        # tắt vượt giao lộ 
        # if self._junction_ahead(self.lane_change_junction_clearance):
        #    self.last_overtaking_reason = 'JUNCTION_AHEAD'
        #    return False

        try:
            started = controller.start(target_lane)
        except (RuntimeError, AttributeError, TypeError):
            started = False

        if not started:
            return False

        self.overtaking_direction = direction
        self.last_overtaking_reason = decision.get('reason', 'SAFE_TO_OVERTAKE')
        self._target_lane_traffic_cache = None
        self._target_lane_traffic_cache_frame = None

        return True
    """
    """
    def _start_overtaking(self, decision, adjacent_traffic):
        controller = self.lane_change_controller

        if controller.active:
            print("[BLOCK] Controller active")
            return False

        if self.lane_change_cooldown_timer > 0:
            print(
                f"[BLOCK] Cooldown: "
                f"{self.lane_change_cooldown_timer / self.fps:.1f}s"
            )
            return False

        if self.speed < self.lane_change_min_speed:
            print("[BLOCK] Speed too low")
            return False

        if not isinstance(decision, dict) or not decision.get('should_overtake', False):
            print(
                f"[BLOCK] Planner rejected: "
                f"{decision.get('reason') if isinstance(decision, dict) else decision}"
            )
            return False

        direction = decision.get('direction')
        target_lane = decision.get('target_lane')

        if direction not in ('left', 'right') or target_lane is None:
            print("[BLOCK] Invalid target lane")
            return False

        traffic = adjacent_traffic.get(direction, {})

        if not self._is_adjacent_lane_safe(direction, adjacent_traffic):
            print(
                f"[BLOCK] Unsafe {direction.upper()} lane | "
                f"Front={traffic.get('front_distance')} | "
                f"Rear={traffic.get('rear_distance')} | "
                f"Front TTC={traffic.get('front_ttc')} | "
                f"Rear TTC={traffic.get('rear_ttc')}"
            )
            return False

        try:
            started = controller.start(target_lane)
        except (RuntimeError, AttributeError, TypeError):
            started = False

        if not started:
            print("[BLOCK] Controller.start() failed")
            return False

        self.overtaking_direction = direction
        self.last_overtaking_reason = decision.get('reason', 'SAFE_TO_OVERTAKE')
        self._target_lane_traffic_cache = None
        self._target_lane_traffic_cache_frame = None

        print(f"[OVERTAKE STARTED] Direction={direction}")

        return True
    """
    def _update_lane_change(self):
        controller = self.lane_change_controller

        if not controller.active:
            return None

        try:
            result = controller.run_step()
        except (RuntimeError, AttributeError, TypeError):
            return None

        if not isinstance(result, dict):
            return None

        if result.get('completed', False):
            self.last_overtaking_reason = 'LANE_CHANGE_COMPLETED'
            self.lane_change_cooldown_timer = self.lane_change_cooldown
            self.overtaking_direction = None
            self._target_lane_traffic_cache = None
            self._target_lane_traffic_cache_frame = None

        elif result.get('failed', False) or result.get('aborted', False):
            self.last_overtaking_reason = 'LANE_CHANGE_ABORTED' if result.get('aborted') else 'LANE_CHANGE_FAILED'
            self.lane_change_cooldown_timer = self.lane_change_cooldown
            self.overtaking_direction = None
            self._target_lane_traffic_cache = None
            self._target_lane_traffic_cache_frame = None

        return result

    def _update_stop_sign(self, stop_signs, frame_num):
        if self.stop_sign_cooldown > 0:
            self.stop_sign_cooldown -= 1

        if self.stop_sign_state == 'STOPPING':
            if self.speed < 2.0:
                self.stop_sign_state = 'STOPPED'
                self.stop_sign_timer = self.stop_sign_stop_frames
            return

        if self.stop_sign_state == 'STOPPED':
            self.stop_sign_timer = max(0, self.stop_sign_timer - 1)
            if self.stop_sign_timer == 0:
                self.stop_sign_state = 'DONE'
            return

        if self.stop_sign_state == 'DONE':
            if self.speed > 15.0:
                self.stop_sign_state = 'NONE'
                self.stop_sign_cooldown = self.stop_sign_cooldown_frames
                self.stop_sign_distance = float('inf')
                self.stop_sign_last_seen_frame = -1
            return

        valid_signs = [d for d in stop_signs if self._safe_distance(d) < 25.0]

        if valid_signs:
            closest = min(valid_signs, key=self._safe_distance)
            distance = self._safe_distance(closest)

            # Chỉ xác nhận khi detection xuất hiện liên tục
            if self.stop_sign_last_seen_frame == frame_num - 1:
                self.stop_sign_timer += 1
            else:
                self.stop_sign_timer = 1

            self.stop_sign_distance = distance
            self.stop_sign_last_seen_frame = frame_num

            # Cần xuất hiện liên tục 0.5 giây
            if self.stop_sign_state == 'NONE' and self.stop_sign_cooldown == 0 and self.stop_sign_timer >= self._seconds_to_frames(0.5):
                self.stop_sign_state = 'APPROACHING'

        elif self.stop_sign_state == 'APPROACHING':
            elapsed = frame_num - self.stop_sign_last_seen_frame

            if elapsed <= self.stop_sign_memory_frames:
                self.stop_sign_distance = max(0.0, self.stop_sign_distance - self.speed / 3.6 * self.stop_sign_estimated_dt)
            else:
                self.stop_sign_state = 'NONE'
                self.stop_sign_distance = float('inf')
                self.stop_sign_last_seen_frame = -1
                self.stop_sign_timer = 0
                return
        else:
            self.stop_sign_timer = 0

        if self.stop_sign_state == 'APPROACHING' and self.stop_sign_distance <= 12.0:
            self.stop_sign_state = 'STOPPING'

    def _get_closest(self, detections):
        valid = [
            d for d in detections
            if isinstance(d, dict) and math.isfinite(self._safe_distance(d))
        ]
        return min(valid, key=self._safe_distance, default=None)

    def _get_same_object_danger(self, dangers, vehicles):
        vehicle_dangers = [d for d in dangers if self._is_vehicle_detection(d)]

        if not vehicle_dangers or not vehicles:
            return None

        closest_vehicle = self._get_closest(vehicles)

        if closest_vehicle is None:
            return None

        vehicle_distance = self._safe_distance(closest_vehicle)

        matching = [d for d in vehicle_dangers
                    if abs(self._safe_distance(d) - vehicle_distance) <= max(5.0, vehicle_distance * 0.25)]

        return min(matching, key=self._safe_distance, default=None)

    def _make_driving_decision(self, light_state, dangers, warnings, overtaking_decision, same_lane_vehicles, adjacent_traffic):
        emergency_distance = self._get_emergency_braking_distance()
        caution_distance = self._get_caution_distance()

        closest_danger = self._get_closest(dangers)
        closest_warning = self._get_closest(warnings)
        closest_vehicle = self._get_closest(same_lane_vehicles)

        danger_distance = self._safe_distance(closest_danger)
        warning_distance = self._safe_distance(closest_warning)
        vehicle_distance = self._safe_distance(closest_vehicle)

        lane_change_active = self.lane_change_controller.active

        light_command = self._get_light_command(light_state)

        if lane_change_active and (light_command is not None or self.stop_sign_state in ('STOPPING', 'STOPPED')):
            self._abort_lane_change_for_stop()

        if light_state == 'RED' and light_command is not None:
            return light_command

        if self.stop_sign_state == 'STOPPING':
            return 0.0, 0.8, 'STOP — SIGN', 'Stopping at stop sign'

        if self.stop_sign_state == 'STOPPED':
            return 0.0, 1.0, 'WAITING — STOP', f'Stopped at sign ({self.stop_sign_timer / self.fps:.1f}s left)'

        if self.stop_sign_state == 'APPROACHING':
            return 0.0, 0.4, 'SLOW — STOP SIGN', f'Stop sign ahead at approximately {self.stop_sign_distance:.1f}m'

        if light_state == 'YELLOW' and light_command is not None:
            return light_command

        if lane_change_active:
            target_traffic = self._get_target_lane_traffic()

            if not target_traffic.get('observed', False):
                return 0.0, 0.5, 'OVERTAKING — CHECK TARGET LANE', 'Target lane traffic information unavailable'

            threat = self._get_target_lane_threat()
            if threat is not None:
                return self._handle_target_lane_threat(threat)

            if self.speed < 5.0:
                return self.lane_change_acceleration, 0.0, 'OVERTAKING — ACCELERATING', 'Accelerating during lane change'

            if self.speed < self.target_speed - 5.0:
                return 0.30, 0.0, 'OVERTAKING — ACCELERATING', 'Building speed during lane change'

            return self.lane_change_cruise_throttle, 0.0, 'OVERTAKING — LANE CHANGE', f'Continuing lane change to {self.overtaking_direction}'

        if danger_distance <= emergency_distance:
            return 0.0, 1.0, 'EMERGENCY BRAKE', f'Emergency obstacle: {self._get_detection_class(closest_danger)} at {danger_distance:.1f}m'

        if vehicle_distance <= emergency_distance:
            return 0.0, 1.0, 'EMERGENCY BRAKE', f'Vehicle too close in ego lane at {vehicle_distance:.1f}m'

        if closest_danger is not None and danger_distance <= emergency_distance * self.danger_multiplier:
            return 0.0, 0.4, 'CAUTION — REDUCE SPEED', f'Danger approaching at {danger_distance:.1f}m'

        if closest_warning is not None and warning_distance <= caution_distance:
            if warning_distance < 10.0:
                return 0.0, 0.5, 'BRAKE — WARNING', f'Warning: {self._get_detection_class(closest_warning)} at {warning_distance:.1f}m'
            return 0.08, 0.0, 'CAUTION', f'Warning: {self._get_detection_class(closest_warning)} at {warning_distance:.1f}m'

        # if closest_vehicle is not None and self._start_overtaking(overtaking_decision, adjacent_traffic):
        #     return 0.30, 0.0, 'OVERTAKING — START', f'Overtaking {self._get_detection_class(closest_vehicle)} on {self.overtaking_direction}'
        if (closest_vehicle is not None and vehicle_distance <= self._get_following_distance() * 2.5 and self.speed < self.target_speed and self._start_overtaking(overtaking_decision, adjacent_traffic)):
            return (0.30, 0.0, 'OVERTAKING — START', f'Overtaking {self._get_detection_class(closest_vehicle)} on {self.overtaking_direction}')
        if closest_vehicle is not None:
            desired_distance = self._get_following_distance()

            # if vehicle_distance <= desired_distance:
                # return 0.0, 0.35, 'FOLLOWING — REDUCE SPEED', f'Vehicle ahead at {vehicle_distance:.1f}m'

            if vehicle_distance <= desired_distance:
                front_speed = self.last_road_info.get('front_speed', 0.0) if isinstance(self.last_road_info, dict) else 0.0
                closing_speed = max(0.0, (self.speed / 3.6) - front_speed)
                gap_error = desired_distance - vehicle_distance

                if closing_speed > 0:
                    brake = float(np.clip(gap_error * 0.015 + closing_speed * 0.025, 0.0, 0.15))
                else:
                    brake = 0.0
                return (0.0, brake, 'FOLLOWING — REDUCE SPEED', f'Vehicle ahead at {vehicle_distance:.1f}m')

            if self.speed > self.target_speed + 5.0:
                return 0.0, 0.2, 'FOLLOWING — SLOW DOWN', f'Over target speed ({self.speed:.0f} km/h), vehicle ahead at {vehicle_distance:.1f}m'

            if vehicle_distance <= desired_distance * 1.5:
                return 0.12, 0.0, 'FOLLOWING — MAINTAIN', f'Maintaining safe gap at {vehicle_distance:.1f}m'

            if self.speed < self.target_speed - 5.0:
                return self._speed_throttle(self.target_speed), 0.0, 'FOLLOWING — ACCELERATE', f'Following vehicle at {vehicle_distance:.1f}m'

            return 0.15, 0.0, 'FOLLOWING — CAUTION', f'Vehicle ahead at {vehicle_distance:.1f}m'

        if self.stop_sign_state == 'DONE':
            return self._speed_throttle(self.target_speed), 0.0, 'DEPARTING STOP', 'Leaving stop sign — accelerating'

        if closest_warning is not None:
            return 0.12, 0.0, 'CAUTION', f'Monitoring warning at {warning_distance:.1f}m'

        if self.speed < self.target_speed - 5.0:
            return self._speed_throttle(self.target_speed), 0.0, 'ACCELERATE', f'Speeding up to {self.target_speed:.0f} km/h'

        if self.speed > self.target_speed + 5.0:
            return 0.0, 0.2, 'SLOW DOWN', f'Reducing from {self.speed:.0f} km/h'

        return self._speed_throttle(self.target_speed), 0.0, 'CRUISE', f'Cruising at {self.speed:.0f} km/h — road clear'

    def _get_obstacle_hazard(self, dangers, vehicles):
        if self.lane_change_controller.active:
            return None

        emergency_distance = self._get_emergency_braking_distance()
        closest_danger = self._get_closest(dangers)
        danger_distance = self._safe_distance(closest_danger)

        if danger_distance <= emergency_distance:
            return (0.0, 1.0, 'EMERGENCY BRAKE', f'Emergency obstacle: {self._get_detection_class(closest_danger)} at {danger_distance:.1f}m')

        vehicle_distance = self._safe_distance(self._get_closest(vehicles))

        if vehicle_distance <= emergency_distance:
            return (0.0, 1.0, 'EMERGENCY BRAKE', f'Vehicle too close in ego lane at {vehicle_distance:.1f}m')

        if danger_distance <= emergency_distance * self.danger_multiplier:
            return (0.0, 0.4, 'CAUTION — REDUCE SPEED', f'Danger approaching at {danger_distance:.1f}m')

        return None

    @staticmethod
    def _arbitrate(decision, hazard):
        """Chọn phương án phanh mạnh hơn (luật thận trọng nhất thắng)."""
        if hazard is not None and hazard[1] > decision[1]:
            return hazard
        return decision

    def _get_rear_alert(self, current_traffic, adjacent_traffic):
        """Danh sách cảnh báo xe phía sau (làn hiện tại + làn kề)."""
        lanes = [('EGO', current_traffic)]
        if isinstance(adjacent_traffic, dict):
            lanes += [('LEFT', adjacent_traffic.get('left')), ('RIGHT', adjacent_traffic.get('right'))]

        alerts = []
        for name, traffic in lanes:
            if not isinstance(traffic, dict) or traffic.get('rear_distance') is None:
                continue
            distance = traffic['rear_distance']
            closing = traffic.get('rear_relative_speed') or 0.0
            ttc = traffic.get('rear_ttc')
            near = name == 'EGO' and distance < self.rear_warning_distance and closing > 0.5
            fast = ttc is not None and ttc < self.rear_warning_ttc
            if near or fast:
                ttc_text = f'{ttc:.1f}s' if ttc is not None and math.isfinite(ttc) else '-'
                alerts.append(f'{name} {distance:.1f}m +{closing * 3.6:.0f}km/h TTC {ttc_text}')
        return alerts

    @staticmethod
    def _format_front(traffic):
        if not isinstance(traffic, dict) or traffic.get('front_distance') is None:
            return 'clear'
        ttc = traffic.get('front_ttc')
        ttc_text = f'{ttc:.1f}s' if ttc is not None and math.isfinite(ttc) else '-'
        return f"{traffic['front_distance']:.1f}m TTC {ttc_text} ({traffic.get('front_source')})"

    def _apply_safety_override(self, throttle, brake, action, reason, current_traffic):
        if not self.safety_enabled:
            return throttle, brake, action, reason, False

        critical = False
        safety_reason = None
        lane_change_active = self.lane_change_controller.active

        if isinstance(current_traffic, dict) and current_traffic.get('observed', False):
            front_distance = current_traffic.get('front_distance')
            front_ttc = current_traffic.get('front_ttc')

            if lane_change_active:
                if front_distance is not None and front_distance < 3.0:
                    critical = True
                    safety_reason = f'Immediate source lane collision risk: {front_distance:.1f}m'
                if front_ttc is not None and front_ttc < 0.7:
                    critical = True
                    safety_reason = f'Immediate source lane TTC: {front_ttc:.2f}s'
            else:
                emergency_distance = self._get_emergency_braking_distance()

                if front_distance is not None and front_distance <= max(self.safety_min_gap, emergency_distance):
                    critical = True
                    safety_reason = f'CARLA front collision risk at {front_distance:.1f}m'
                elif front_distance is not None and front_distance <= emergency_distance * self.caution_multiplier:
                    brake = max(brake, self.safety_brake_min)
                    throttle = 0.0
                    action = 'SAFETY — FRONT GAP'
                    safety_reason = f'Insufficient front gap: {front_distance:.1f}m'

                if front_ttc is not None and front_ttc < self.safety_ttc_critical:
                    critical = True
                    safety_reason = f'Critical front TTC: {front_ttc:.2f}s'
                elif front_ttc is not None and front_ttc < self.safety_ttc_warning:
                    brake = max(brake, 0.4)
                    throttle = 0.0
                    action = 'SAFETY — FRONT TTC'
                    safety_reason = f'Low front TTC: {front_ttc:.2f}s'
                """
                # Vùng giao lộ: không có vạch kẻ, camera kém tin cậy -> bám xe theo khoảng cách
                if self.in_junction_zone and not critical and safety_reason is None and front_distance is not None:
                    # Các mức phanh gần hơn đã có ở trên (FRONT GAP 0.35, EMERGENCY 1.0) -> ở đây chỉ nhả ga sớm
                    closing = current_traffic.get('front_relative_speed') or 0.0   # > 0: đang lại gần
                    coast_distance = self._get_following_distance() * self.junction_coast_factor
                    if front_distance <= coast_distance and closing > -self.junction_pull_away_speed:
                        action = 'JUNCTION — SLOW'
                        safety_reason = f'Vehicle on path in junction at {front_distance:.1f}m — coasting'
                """
        if critical:
            return 0.0, self.safety_brake_max, 'SAFETY — EMERGENCY BRAKE', safety_reason or 'Critical collision risk', True

        if safety_reason is not None:
            return 0.0, brake, action, safety_reason, False

        return throttle, brake, action, reason, False

    def _get_lane_change_steer(self, wp_steer, lane_change_result, lane_steer, lanes_found):
        if isinstance(lane_change_result, dict) and self._valid_number(lane_change_result.get('steer')):
            return float(np.clip(float(lane_change_result['steer']), -1.0, 1.0))

        if self.lane_change_controller.state == 'LANE_FOLLOW' and lanes_found >= 3 and abs(lane_steer) < 0.5:
            return float(np.clip(0.85 * wp_steer + 0.15 * lane_steer, -1.0, 1.0))

        return wp_steer

    def _smooth_steer(self, steer, lane_change_active):
        alpha = 0.9 if lane_change_active else 0.85
        steer = float(np.clip(steer, -1.0, 1.0))
        smoothed = alpha * steer + (1.0 - alpha) * self.prev_steer
        self.prev_steer = float(np.clip(smoothed, -1.0, 1.0))
        return self.prev_steer

    @staticmethod
    def _get_urgency(action):
        if 'EMERGENCY' in action or 'RED' in action or 'CRITICAL' in action:
            return 'CRITICAL'
        if 'BRAKE' in action or 'STOP' in action:
            return 'HIGH'
        if 'SAFETY' in action or 'CAUTION' in action or 'YELLOW' in action or 'SLOW' in action:
            return 'MEDIUM'
        if 'OVERTAKING' in action:
            return 'MEDIUM'
        return 'LOW'

    def decide_and_control(self, detections: list[dict], lane_data: dict, frame_num: int) -> dict:
        self._current_frame_num = frame_num
        self._target_lane_traffic_cache = None
        self._target_lane_traffic_cache_frame = None

        velocity = self.vehicle.get_velocity()
        self.speed = 3.6 * math.sqrt(velocity.x ** 2 + velocity.y ** 2 + velocity.z ** 2)
        if self.speed < 1.0:
            self._speed_integral = 0.0           # đứng yên (đèn đỏ, kẹt xe) -> bắt đầu lại từ đầu

        try:
            yaw = self.vehicle.get_transform().rotation.yaw
            if self._prev_yaw is not None:
                raw_yaw_rate = math.radians((yaw - self._prev_yaw + 180.0) % 360.0 - 180.0) / self.dt
                a = self.yaw_rate_smoothing
                self.yaw_rate = (1.0 - a) * self.yaw_rate + a * raw_yaw_rate
            self._prev_yaw = yaw
        except (RuntimeError, AttributeError):
            self.yaw_rate = 0.0

        if self.lane_change_cooldown_timer > 0:
            self.lane_change_cooldown_timer -= 1

        detections = [d for d in (detections or []) if isinstance(d, dict)]
        lane_data = lane_data if isinstance(lane_data, dict) else {}

        wp_steer, on_road = self._get_waypoint_steer()

        try:
            lane_steer = float(np.clip(float(lane_data.get('steering', 0.0)), -1.0, 1.0))
            if not math.isfinite(lane_steer):
                lane_steer = 0.0
        except (TypeError, ValueError):
            lane_steer = 0.0

        try:
            lanes_found = max(0, int(lane_data.get('lines_found', 0) or 0))
        except (TypeError, ValueError):
            lanes_found = 0

        ego_path = self._get_ego_path(self.lane_traffic_range)
        current_wp = self._get_current_waypoint()
        if current_wp is not None and current_wp.is_junction:
            self._last_junction_frame = frame_num
        self.in_junction_zone = (frame_num - self._last_junction_frame <= self._seconds_to_frames(self.junction_exit_time) or self._junction_ahead(10.0))
        light_state, self.light_stop_distance = self._get_traffic_light_ahead(ego_path)
        if light_state is None:                    # không có vạch dừng phía trước
            self._light_commit_id = None
            light_state = self._get_fallback_light_state(current_wp)

        frame_shape = self._get_camera_frame_shape(lane_data)
        ego_lane_bounds = self.get_ego_lane_image_bounds(frame_shape) if frame_shape is not None else None
        same_lane_detections = []
        other_lane_detections = []

        for detection in detections:
            if self._is_in_ego_lane(detection, frame_shape, ego_lane_bounds):
                same_lane_detections.append(detection)
            else:
                other_lane_detections.append(detection)

        same_lane_dangers = [d for d in same_lane_detections if str(d.get('threat', '')).upper() == 'DANGER']
        same_lane_warnings = [d for d in same_lane_detections if str(d.get('threat', '')).upper() == 'WARNING']
        same_lane_vehicles = [d for d in same_lane_detections if self._is_vehicle_detection(d)]

        same_lane_dangers.sort(key=self._safe_distance)
        same_lane_warnings.sort(key=self._safe_distance)
        same_lane_vehicles.sort(key=self._safe_distance)

        stop_signs = [d for d in detections if self._get_detection_class(d) == 'stop sign']
        self._update_stop_sign(stop_signs, frame_num)

        overtaking_info = self._analyze_overtaking(same_lane_detections)
        road_info = overtaking_info['road_info']
        adjacent_traffic = overtaking_info['adjacent_traffic']
        overtaking_decision = overtaking_info['decision']

        self.last_road_info = road_info
        self.last_adjacent_traffic = adjacent_traffic

        current_traffic = self._get_current_lane_traffic(road_info, ego_path)
        rear_alert = self._get_rear_alert(current_traffic, adjacent_traffic)
        alert_key = tuple(a.split(' ')[0] for a in rear_alert)
        if rear_alert and (alert_key != self._last_rear_alert or frame_num - self._last_rear_alert_frame >= self.fps):
            # print(f"[REAR WARNING] Frame={frame_num} | " + " | ".join(rear_alert))
            self._last_rear_alert_frame = frame_num
        self._last_rear_alert = alert_key

        lane_change_result = self._update_lane_change()
        self.last_lane_change_result = lane_change_result

        controller = self.lane_change_controller
        lane_change_state_before = (controller.active, controller.state)

        throttle, brake, action, reason = self._make_driving_decision(
            light_state,
            same_lane_dangers,
            same_lane_warnings,
            overtaking_decision,
            same_lane_vehicles,
            adjacent_traffic
        )

        # Vừa bắt đầu / vừa hủy chuyển làn trong bước quyết định -> lấy góc lái theo quỹ đạo mới ngay frame này
        if controller.active and (controller.active, controller.state) != lane_change_state_before:
            lane_change_result = self._update_lane_change()
            self.last_lane_change_result = lane_change_result

        hazard = self._get_obstacle_hazard(same_lane_dangers, same_lane_vehicles)
        throttle, brake, action, reason = self._arbitrate((throttle, brake, action, reason), hazard)

        throttle, brake, action, reason, safety_override = self._apply_safety_override(throttle, brake, action, reason, current_traffic)

        steer = self._get_lane_change_steer(wp_steer, lane_change_result, lane_steer, lanes_found)

        lane_change_active = self.lane_change_controller.active or lane_change_result is not None
        steer = self._smooth_steer(steer, lane_change_active)

        control = carla.VehicleControl()
        control.throttle = float(np.clip(throttle, 0.0, 1.0))
        control.brake = float(np.clip(brake, 0.0, 1.0))
        control.steer = float(np.clip(steer, -1.0, 1.0))
        control.hand_brake = False

        if control.brake > 0.0:
            control.throttle = 0.0

        self.vehicle.apply_control(control)

        # Chẩn đoán: in nguồn gây phanh mạnh ngay khi bắt đầu phanh (không đổi cách lái)
        if control.brake >= 0.5 and action != self._last_brake_log_action:
            nearest = same_lane_vehicles[0] if same_lane_vehicles else None
            camera_text = (
                f"{nearest.get('class')} {self._safe_distance(nearest):.1f}m bbox={nearest.get('bbox')} ({nearest.get('lane_check')})"
                if nearest else 'none'
            )
            """
            print(
                f"[BRAKE] Frame={frame_num} | Speed={self.speed:.1f} km/h | Brake={control.brake:.2f} | "
                f"Action={action} | Reason={reason} | FrontSource={current_traffic.get('front_source', 'unknown')} | "
                f"Front={self._format_front(current_traffic)} | CameraSameLane={camera_text} | "
                f"SameLaneDetections={len(same_lane_detections)} | OtherLaneDetections={len(other_lane_detections)} | "
                f"Junction={self.in_junction_zone}"
            )
            """
        self._last_brake_log_action = action if control.brake >= 0.5 else None

        controller = self.lane_change_controller

        decision = {
            'action': action,
            'reason': reason,
            'urgency': self._get_urgency(action),
            'speed': self.speed,
            'throttle': control.throttle,
            'brake': control.brake,
            'steer': control.steer,
            'steering_cv': lane_steer,
            'wp_steer': wp_steer,
            'n_detections': len(detections),
            'n_dangers': len(same_lane_dangers),
            'n_warnings': len(same_lane_warnings),
            'n_same_lane_vehicles': len(same_lane_vehicles),
            'n_other_lane_detections': len(other_lane_detections),
            'light': light_state,
            'light_stop_distance': self.light_stop_distance,
            'on_road': on_road,
            'stop_sign': self.stop_sign_state,
            'stop_sign_distance': self.stop_sign_distance if math.isfinite(self.stop_sign_distance) else None,
            'frame': frame_num,
            'road_type': road_info.get('road_type', 'UNKNOWN') if isinstance(road_info, dict) else 'UNKNOWN',
            'current_lane_id': road_info.get('current_lane_id') if isinstance(road_info, dict) else None,
            'overtaking_active': controller.active,
            'overtaking_direction': self.overtaking_direction,
            'overtaking_reason': overtaking_decision.get('reason', 'UNKNOWN') if isinstance(overtaking_decision, dict) else 'UNKNOWN',
            'adjacent_traffic': adjacent_traffic,
            'current_lane_traffic': current_traffic,
            'target_lane_traffic': self._get_target_lane_traffic() if controller.active else None,
            'lane_change_target_observed': bool(
                adjacent_traffic.get(self.overtaking_direction, {}).get('observed', False)
            ) if self.overtaking_direction in ('left', 'right') else False,
            'lane_change_state': controller.state,
            'target_lane_id': controller.target_lane_id,
            'lane_follow_active': controller.state == 'LANE_FOLLOW',
            'lane_change_completed': lane_change_result.get('completed', False) if isinstance(lane_change_result, dict) else False,
            'lane_change_failed': lane_change_result.get('failed', False) if isinstance(lane_change_result, dict) else False,
            'safety_override': safety_override,
            'rear_alert': rear_alert,
            'emergency_distance': self._get_emergency_braking_distance(),
            'caution_distance': self._get_caution_distance(),
            'closest_danger_distance': self._safe_distance(same_lane_dangers[0]) if same_lane_dangers else None,
            'closest_vehicle_distance': self._safe_distance(same_lane_vehicles[0]) if same_lane_vehicles else None,
            'closest_warning_distance': self._safe_distance(same_lane_warnings[0]) if same_lane_warnings else None
        }

        self.log.append(decision)

        if frame_num % 20 == 0:
            target_traffic = decision['target_lane_traffic']
            target_front = target_traffic.get('front_distance') if isinstance(target_traffic, dict) else None
            target_rear = target_traffic.get('rear_distance') if isinstance(target_traffic, dict) else None
            """
            print(
                f"[CONTROL] Frame={frame_num} | "
                f"Speed={self.speed:.1f} km/h | "
                f"Throttle={control.throttle:.2f} | "
                f"Brake={control.brake:.2f} | "
                f"Steer={control.steer:.2f} | "
                f"LaneChange={controller.active} | "
                f"State={controller.state} | "
                f"TargetFront={target_front} | "
                f"TargetRear={target_rear} | "
                f"Safety={safety_override} | "
                f"Front={self._format_front(current_traffic)} | "
                f"Rear={'; '.join(rear_alert) if rear_alert else 'clear'} | "
                f"Action={action} | Reason={reason}"
            )
            """
        return decision
    
    def _start_overtaking(self, decision, adjacent_traffic):
        controller = self.lane_change_controller

        if controller.active or self.lane_change_cooldown_timer > 0:
            print("[OVERTAKE BLOCKED] Controller active or cooldown")
            return False

        if self.speed < self.lane_change_min_speed:
            print(f"[OVERTAKE BLOCKED] Speed too low: {self.speed:.1f} km/h")
            return False

        if not isinstance(decision, dict) or not decision.get('should_overtake', False):
            print(f"[OVERTAKE BLOCKED] Planner rejected: {decision}")
            return False

        target_lane = decision.get('target_lane')
        direction = decision.get('direction')

        if target_lane is None or direction not in ('left', 'right'):
            print("[OVERTAKE BLOCKED] Invalid target lane or direction")
            return False

        if not self._is_adjacent_lane_safe(direction, adjacent_traffic):
            print(f"[OVERTAKE BLOCKED] Adjacent lane unsafe: {direction}")
            return False

        # if self._junction_ahead(self.lane_change_junction_clearance):
        #     print("[OVERTAKE BLOCKED] Junction ahead")
        #   self.last_overtaking_reason = 'JUNCTION_AHEAD'
        #    return False

        try:
            started = controller.start(target_lane)
        except (RuntimeError, AttributeError, TypeError):
            started = False

        if not started:
            print("[OVERTAKE BLOCKED] Controller failed to start")
            return False

        self.overtaking_direction = direction
        self.last_overtaking_reason = decision.get('reason', 'SAFE_TO_OVERTAKE')
        self._target_lane_traffic_cache = None
        self._target_lane_traffic_cache_frame = None

        print(f"[OVERTAKE STARTED] Direction={direction}")

        return True
    