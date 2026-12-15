
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.database import DatabaseManager

db = DatabaseManager()

try:
    db.connect()

    # Tạo phiên mô phỏng thử nghiệm
    session_id = db.create_session(
        scenario="driving_log_test",
        map_name="Town01",
        target_speed=35
    )

    # Dữ liệu điều khiển thử nghiệm
    logs = [
        {
            "frame": 100,
            "speed": 32.5,
            "action": "OVERTAKING",
            "reason": "Vehicle detected ahead",
            "throttle": 0.4,
            "brake": 0.0,
            "steer": 0.15,
            "urgency": "MEDIUM",
            "lane_change_state": "CHANGING_LANE",
            "safety_override": False
        }
    ]

    # Ghi dữ liệu vào driving_logs
    inserted = db.insert_driving_logs(session_id, logs)

    print("Session ID:", session_id)
    print("Inserted logs:", inserted)

    # Kết thúc phiên thử nghiệm
    db.finish_session(
        session_id=session_id,
        total_frames=100,
        duration_seconds=5.0,
        status="completed"
    )

    print("DATABASE TEST: SUCCESS")

except Exception as e:
    print("DATABASE TEST FAILED:", e)

finally:
    db.close()


# python tests\test_database.py