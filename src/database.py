
import os
from urllib.parse import urlparse, unquote

import mysql.connector


class DatabaseManager:
    """
    Quản lý kết nối MySQL Railway và lưu dữ liệu mô phỏng CARLA.
    """

    def __init__(self):
        self.connection = None

    def _get_config(self):
        """
        Đọc thông tin kết nối từ biến môi trường.
        Ưu tiên MYSQL_PUBLIC_URL khi chạy project trên máy Windows.
        """

        database_url = os.getenv("MYSQL_PUBLIC_URL") or os.getenv("MYSQL_URL")

        if database_url:
            parsed = urlparse(database_url)

            return {
                "host": parsed.hostname,
                "port": parsed.port or 3306,
                "user": unquote(parsed.username or ""),
                "password": unquote(parsed.password or ""),
                "database": parsed.path.lstrip("/"),
                "connection_timeout": 10,
            }

        # Phương án cấu hình bằng từng biến riêng
        return {
            "host": os.getenv("MYSQL_PUBLIC_HOST"),
            "port": int(os.getenv("MYSQL_PUBLIC_PORT", "3306")),
            "user": os.getenv("MYSQLUSER"),
            "password": os.getenv("MYSQLPASSWORD"),
            "database": os.getenv("MYSQLDATABASE"),
            "connection_timeout": 10,
        }

    def connect(self):
        """Thiết lập kết nối tới MySQL."""

        if self.connection and self.connection.is_connected():
            return True

        config = self._get_config()

        if not config["host"] or not config["user"]:
            raise ValueError("Thiếu thông tin kết nối MySQL. Hãy kiểm tra MYSQL_PUBLIC_URL.")

        self.connection = mysql.connector.connect(**config)

        print("[DATABASE] Connected to MySQL successfully.")
        return True

    def _get_connection(self):
        """Đảm bảo kết nối vẫn hoạt động."""

        if self.connection is None or not self.connection.is_connected():
            self.connect()

        return self.connection

    def create_session(self, scenario, map_name, target_speed):
        """
        Tạo một phiên mô phỏng mới trong simulation_sessions.

        Returns:
            int: ID của phiên mô phỏng vừa tạo.
        """

        conn = self._get_connection()
        cursor = conn.cursor()

        query = """
            INSERT INTO simulation_sessions (
                scenario, map_name, target_speed, start_time, status
            )
            VALUES (%s, %s, %s, NOW(), %s)
        """

        try:
            cursor.execute(query, (scenario, map_name, target_speed, "running"))
            conn.commit()

            session_id = cursor.lastrowid

            print(f"[DATABASE] Created session ID: {session_id}")
            return session_id

        except Exception:
            conn.rollback()
            raise

        finally:
            cursor.close()

    def insert_driving_logs(self, session_id, logs):
        """
        Lưu nhiều bản ghi điều khiển xe vào driving_logs.

        logs: danh sách các dictionary chứa dữ liệu từng frame.
        """

        if not logs:
            return 0

        conn = self._get_connection()
        cursor = conn.cursor()

        query = """
            INSERT INTO driving_logs (
                session_id, frame, speed, action, reason, throttle,
                brake, steer, urgency, lane_change_state, safety_override
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """

        values = []

        for log in logs:
            values.append((
                session_id,
                log.get("frame"),
                log.get("speed"),
                log.get("action"),
                log.get("reason"),
                log.get("throttle"),
                log.get("brake"),
                log.get("steer"),
                log.get("urgency"),
                log.get("lane_change_state"),
                log.get("safety_override", False),
            ))

        try:
            cursor.executemany(query, values)
            conn.commit()

            return cursor.rowcount

        except Exception:
            conn.rollback()
            raise

        finally:
            cursor.close()

    def finish_session(self, session_id, total_frames, duration_seconds, status="completed"):
        """Cập nhật thông tin khi phiên mô phỏng kết thúc."""

        conn = self._get_connection()
        cursor = conn.cursor()

        query = """
            UPDATE simulation_sessions
            SET end_time = NOW(), total_frames = %s,
                duration_seconds = %s, status = %s
            WHERE id = %s
        """

        try:
            cursor.execute(query, (total_frames, duration_seconds, status, session_id))
            conn.commit()

            print(f"[DATABASE] Finished session ID: {session_id}")

        except Exception:
            conn.rollback()
            raise

        finally:
            cursor.close()

    def close(self):
        """Đóng kết nối MySQL."""

        if self.connection and self.connection.is_connected():
            self.connection.close()
            print("[DATABASE] Connection closed.")

