# -*- coding: utf-8 -*-
"""
Smart-Waste-Sorting-System
Thread-Safe State Manager & Persistent SQLite Storage
Separates current-run telemetry from lifetime audit records.
"""

import os
import sqlite3
import threading
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any
import numpy as np

DB_FILE = os.path.join(os.path.dirname(__file__), "waste_sorting_events.db")

class DashboardState:
    """
    Thread-safe state manager singleton for Smart-Waste-Sorting-System.
    """
    _instance = None
    _lock = threading.RLock()

    def __new__(cls, *args, **kwargs):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(DashboardState, cls).__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self):
        if self._initialized:
            return
        with self._lock:
            self._initialized = True
            self.state_lock = threading.RLock()
            self.db_path = DB_FILE

            # Current Run Tracking
            self.current_run_id = 1

            # Hardware & Connection Status
            self.coppelia_connected = False
            self.sim_state = "STOPPED"  # STOPPED, RUNNING, PAUSED, DISCONNECTED
            self.camera_connected = False
            self.classifier_status = "INITIALIZING"  # READY, ERROR, OFFLINE
            self.robot_state = "IDLE"  # IDLE, PICKING, SORTING, ERROR, OFFLINE
            self.conveyor_state = "STOPPED"  # RUNNING, STOPPED (PICKUP), REJECT_MODE, STOPPED
            self.current_stage = "READY"  # READY, IN_TRANSIT, DETECTED, CLASSIFIED, WAITING_PICKUP, SORTING, VERIFIED_PLACEMENT, CONFIRMED_FAILURE, UNVERIFIED

            # Live Vision Telemetry
            self.latest_frame: Optional[np.ndarray] = None
            self.latest_frame_time: float = 0.0
            self.latest_inspection: Dict[str, Any] = self._initial_inspection_dict()

            # Configuration & Thresholds
            self.low_confidence_threshold = 0.70  # Flag below 70%

            # Command Pipeline (UI -> Controller)
            self.pending_command: Optional[str] = None
            self.command_in_progress: bool = False

            # In-memory System Logs (Ring buffer of last 100 entries)
            self.logs: List[Dict[str, str]] = []

            # Initialize Database
            self._init_db()
            self._add_log("INFO", "Smart-Waste-Sorting-System state manager initialized.")

    def _initial_inspection_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": None,
            "category": None,
            "confidence": 0.0,
            "raw_probs": {"carton": 0.0, "glass": 0.0, "metal": 0.0, "plastic": 0.0},
            "low_confidence": False,
            "processing_time": 0.0,
            "stage": "READY",
            "destination": None
        }

    def _init_db(self):
        """Initializes SQLite tables and migrates schema if needed."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id INTEGER NOT NULL DEFAULT 1,
                    timestamp TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    category TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    destination TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    processing_time REAL NOT NULL,
                    details TEXT
                )
            """)
            
            # Check if run_id column exists for existing databases
            cursor.execute("PRAGMA table_info(events)")
            columns = [row[1] for row in cursor.fetchall()]
            if "run_id" not in columns:
                cursor.execute("ALTER TABLE events ADD COLUMN run_id INTEGER NOT NULL DEFAULT 1")

            cursor.execute("CREATE INDEX IF NOT EXISTS idx_run_id ON events(run_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_timestamp ON events(timestamp)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_category ON events(category)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_outcome ON events(outcome)")
            conn.commit()

            # Determine next run_id based on database max
            cursor.execute("SELECT MAX(run_id) FROM events")
            row = cursor.fetchone()
            if row and row[0] is not None:
                self.current_run_id = row[0] + 1
            else:
                self.current_run_id = 1

    def _add_log(self, level: str, message: str):
        """Appends a timestamped log entry to the ring buffer."""
        ts = datetime.now().strftime("%H:%M:%S")
        entry = {"timestamp": ts, "level": level, "message": message}
        self.logs.append(entry)
        if len(self.logs) > 100:
            self.logs.pop(0)

    # -------------------------------------------------------------------------
    # Public Controller API (Thread-Safe)
    # -------------------------------------------------------------------------

    def update_telemetry(self,
                         coppelia_connected: bool,
                         sim_state: str,
                         camera_connected: bool,
                         robot_state: str,
                         conveyor_state: str,
                         current_stage: str):
        with self.state_lock:
            self.coppelia_connected = coppelia_connected
            self.sim_state = sim_state
            self.camera_connected = camera_connected
            self.robot_state = robot_state
            self.conveyor_state = conveyor_state
            self.current_stage = current_stage

    def set_classifier_status(self, status: str, log_msg: Optional[str] = None):
        with self.state_lock:
            self.classifier_status = status
            if log_msg:
                self._add_log("INFO" if status == "READY" else "ERROR", log_msg)

    def set_latest_frame(self, frame: np.ndarray):
        with self.state_lock:
            self.latest_frame = frame
            self.latest_frame_time = time.time()
            self.camera_connected = True

    def record_inspection(self,
                          category: str,
                          confidence: float,
                          raw_probs: Dict[str, float],
                          processing_time: float,
                          destination: str,
                          stage: str = "CLASSIFIED"):
        with self.state_lock:
            is_low_conf = confidence < self.low_confidence_threshold
            ts_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            self.latest_inspection = {
                "timestamp": ts_str,
                "category": category,
                "confidence": confidence,
                "raw_probs": raw_probs,
                "low_confidence": is_low_conf,
                "processing_time": processing_time,
                "stage": stage,
                "destination": destination
            }

            log_level = "WARNING" if is_low_conf else "INFO"
            self._add_log(log_level, f"Inspected: {category.upper()} ({confidence*100:.1f}%) -> Destination: {destination}")

            # Persist inspection event to SQLite under current_run_id
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    INSERT INTO events (run_id, timestamp, stage, category, confidence, destination, outcome, processing_time, details)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    self.current_run_id,
                    ts_str,
                    "INSPECTION",
                    category,
                    confidence,
                    destination,
                    "FLAGGED_MANUAL" if is_low_conf else "CLASSIFIED",
                    processing_time,
                    f"Confidence: {confidence*100:.2f}%"
                ))
                conn.commit()

    def record_sorting_result(self,
                              category: str,
                              confidence: float,
                              destination: str,
                              outcome: str,
                              processing_time: float,
                              details: str = ""):
        """
        Records the verified sorting result (SUCCESS, FAILED, UNVERIFIED).
        """
        with self.state_lock:
            ts_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    INSERT INTO events (run_id, timestamp, stage, category, confidence, destination, outcome, processing_time, details)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    self.current_run_id,
                    ts_str,
                    "SORTED" if outcome == "SUCCESS" else ("REJECTED" if outcome == "FAILED" else "UNVERIFIED"),
                    category,
                    confidence,
                    destination,
                    outcome,
                    processing_time,
                    details
                ))
                conn.commit()

            lvl = "SUCCESS" if outcome == "SUCCESS" else ("WARNING" if outcome == "UNVERIFIED" else "ERROR")
            self._add_log(lvl, f"Sorting result: {outcome} for {category.upper()} -> {destination}")

    def log(self, level: str, message: str):
        with self.state_lock:
            self._add_log(level, message)

    def request_command(self, cmd: str):
        """Dispatches an operator command (START, PAUSE, STOP, RESET)."""
        with self.state_lock:
            self.pending_command = cmd
            self._add_log("INFO", f"Operator command: {cmd}")

    def consume_command(self) -> Optional[str]:
        """Called by controller to retrieve and clear pending command."""
        with self.state_lock:
            cmd = self.pending_command
            self.pending_command = None
            return cmd

    def reset_current_run(self):
        """
        CRITICAL RESET:
        Resets current-run counters, diagnostics, and increments run_id.
        Preserves all persistent historical events in SQLite.
        """
        with self.state_lock:
            self.current_run_id += 1
            self.latest_inspection = self._initial_inspection_dict()
            self.current_stage = "READY"
            self.robot_state = "IDLE"
            self.conveyor_state = "STOPPED"
            self._add_log("SUCCESS", f"Current-run counters reset. Starting clean Run #{self.current_run_id}. System READY.")

    def reset_all_database_history(self):
        """Clears all historical records in SQLite upon explicit operator confirmation."""
        with self.state_lock:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("DELETE FROM events")
                conn.commit()
            self.current_run_id = 1
            self.latest_inspection = self._initial_inspection_dict()
            self.current_stage = "READY"
            self._add_log("WARNING", "All historical records deleted by operator.")

    # -------------------------------------------------------------------------
    # Metrics & Query API
    # -------------------------------------------------------------------------

    def get_metrics(self) -> Dict[str, Any]:
        """Backwards compatibility alias for get_run_metrics."""
        return self.get_run_metrics()

    def get_run_metrics(self, run_id: Optional[int] = None) -> Dict[str, Any]:
        """
        Calculates metrics for a specific run (defaults to current_run_id).
        Success Rate Formula: Verified Successful Sorts / (Verified Successful Sorts + Confirmed Failures) * 100.
        Excludes unverified outcomes. Returns None (rendered as N/A) if no eligible outcomes.
        """
        target_run = run_id if run_id is not None else self.current_run_id

        with self.state_lock:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()

                cursor.execute("""
                    SELECT 
                        COUNT(CASE WHEN stage = 'INSPECTION' THEN 1 END) as total_inspected,
                        COUNT(CASE WHEN outcome = 'SUCCESS' THEN 1 END) as total_sorted,
                        COUNT(CASE WHEN outcome = 'FAILED' THEN 1 END) as total_failed,
                        COUNT(CASE WHEN outcome = 'UNVERIFIED' THEN 1 END) as total_unverified,
                        AVG(CASE WHEN outcome = 'SUCCESS' THEN processing_time END) as avg_time
                    FROM events
                    WHERE run_id = ?
                """, (target_run,))
                row = cursor.fetchone()
                total_inspected = row['total_inspected'] or 0
                total_sorted = row['total_sorted'] or 0
                total_failed = row['total_failed'] or 0
                total_unverified = row['total_unverified'] or 0
                avg_time = row['avg_time']

                # Per-category counts for verified successful sorts in this run
                cursor.execute("""
                    SELECT category, COUNT(*) as count 
                    FROM events 
                    WHERE run_id = ? AND outcome = 'SUCCESS'
                    GROUP BY category
                """, (target_run,))
                category_counts = {"carton": 0, "glass": 0, "metal": 0, "plastic": 0}
                for r in cursor.fetchall():
                    cat = r['category'].lower()
                    if cat in category_counts:
                        category_counts[cat] = r['count']

                # Last event timestamp per category
                cursor.execute("""
                    SELECT category, MAX(timestamp) as last_ts
                    FROM events
                    WHERE run_id = ? AND outcome = 'SUCCESS'
                    GROUP BY category
                """, (target_run,))
                last_sorted = {}
                for r in cursor.fetchall():
                    last_sorted[r['category'].lower()] = r['last_ts']

            eligible_total = total_sorted + total_failed
            if eligible_total > 0:
                success_rate = (total_sorted / eligible_total) * 100.0
            else:
                success_rate = None  # Rendered as N/A

            return {
                "run_id": target_run,
                "total_inspected": total_inspected,
                "total_sorted": total_sorted,
                "total_failed": total_failed,
                "total_unverified": total_unverified,
                "success_rate": success_rate,
                "avg_processing_time": avg_time,
                "category_counts": category_counts,
                "last_sorted": last_sorted
            }

    def get_lifetime_metrics(self) -> Dict[str, Any]:
        """Calculates aggregated metrics across ALL historical runs."""
        with self.state_lock:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()

                cursor.execute("""
                    SELECT 
                        COUNT(CASE WHEN stage = 'INSPECTION' THEN 1 END) as total_inspected,
                        COUNT(CASE WHEN outcome = 'SUCCESS' THEN 1 END) as total_sorted,
                        COUNT(CASE WHEN outcome = 'FAILED' THEN 1 END) as total_failed,
                        COUNT(CASE WHEN outcome = 'UNVERIFIED' THEN 1 END) as total_unverified,
                        AVG(CASE WHEN outcome = 'SUCCESS' THEN processing_time END) as avg_time
                    FROM events
                """)
                row = cursor.fetchone()
                total_inspected = row['total_inspected'] or 0
                total_sorted = row['total_sorted'] or 0
                total_failed = row['total_failed'] or 0
                total_unverified = row['total_unverified'] or 0
                avg_time = row['avg_time']

                cursor.execute("""
                    SELECT category, COUNT(*) as count 
                    FROM events 
                    WHERE outcome = 'SUCCESS'
                    GROUP BY category
                """)
                category_counts = {"carton": 0, "glass": 0, "metal": 0, "plastic": 0}
                for r in cursor.fetchall():
                    cat = r['category'].lower()
                    if cat in category_counts:
                        category_counts[cat] = r['count']

                cursor.execute("""
                    SELECT category, MAX(timestamp) as last_ts
                    FROM events
                    WHERE outcome = 'SUCCESS'
                    GROUP BY category
                """)
                last_sorted = {}
                for r in cursor.fetchall():
                    last_sorted[r['category'].lower()] = r['last_ts']

            eligible_total = total_sorted + total_failed
            if eligible_total > 0:
                success_rate = (total_sorted / eligible_total) * 100.0
            else:
                success_rate = None

            return {
                "total_inspected": total_inspected,
                "total_sorted": total_sorted,
                "total_failed": total_failed,
                "total_unverified": total_unverified,
                "success_rate": success_rate,
                "avg_processing_time": avg_time,
                "category_counts": category_counts,
                "last_sorted": last_sorted
            }

    def get_recent_events(self, limit: int = 50, outcome_filter: Optional[str] = None, run_filter: Optional[int] = None) -> List[Dict[str, Any]]:
        """Fetches events from SQLite with optional outcome and run filtering."""
        with self.state_lock:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()

                query = "SELECT id, run_id, timestamp, stage, category, confidence, destination, outcome, processing_time, details FROM events"
                conditions = []
                params = []

                if outcome_filter and outcome_filter != "ALL":
                    conditions.append("outcome = ?")
                    params.append(outcome_filter)

                if run_filter is not None:
                    conditions.append("run_id = ?")
                    params.append(run_filter)

                if conditions:
                    query += " WHERE " + " AND ".join(conditions)

                query += " ORDER BY id DESC LIMIT ?"
                params.append(limit)

                cursor.execute(query, tuple(params))
                return [dict(r) for r in cursor.fetchall()]

    def get_logs(self) -> List[Dict[str, str]]:
        with self.state_lock:
            return list(self.logs)

# Global singleton instance
state = DashboardState()
