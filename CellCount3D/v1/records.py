import sqlite3
import json
from datetime import datetime
from config import settings

class RecordsDB:
    def __init__(self, db_path=None):
        self.db_path = db_path or settings.output.records_db
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS job_records (
                    job_id TEXT PRIMARY KEY,
                    job_ticket_no TEXT,
                    start_time TEXT,
                    end_time TEXT,
                    status TEXT,
                    result_summary TEXT,
                    error_message TEXT
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS specimen_records (
                    specimen_rfid TEXT PRIMARY KEY,
                    job_id TEXT,
                    rfid_27 TEXT,
                    cell_count REAL,
                    viability REAL,
                    process_time REAL,
                    FOREIGN KEY(job_id) REFERENCES job_records(job_id)
                )
            """)

    def create_job(self, job_id, job_ticket_no):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO job_records (job_id, job_ticket_no, start_time, status) VALUES (?, ?, ?, ?)",
                (job_id, job_ticket_no, datetime.now().isoformat(), "RUNNING")
            )

    def update_job_status(self, job_id, status, result_summary=None, error_message=None):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "UPDATE job_records SET status = ?, end_time = ?, result_summary = ?, error_message = ? WHERE job_id = ?",
                (status, datetime.now().isoformat(), result_summary, error_message, job_id)
            )

    def add_specimen_record(self, specimen_rfid, job_id, rfid_27, cell_count, viability, process_time):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO specimen_records (specimen_rfid, job_id, rfid_27, cell_count, viability, process_time) VALUES (?, ?, ?, ?, ?, ?)",
                (specimen_rfid, job_id, rfid_27, cell_count, viability, process_time)
            )
