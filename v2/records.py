"""
records.py - SQLite 執行紀錄管理

Schema:
    records 表 — 每個實際存在的 RFID_41（資料夾）一列
    specimen_rfid_guid 不記錄（無法對應回哪個 GUID）
    同一工單的所有列共享相同的 counting_result（完整字串）

狀態流轉:
    pending → running → success
                      → failed
"""

import sqlite3
import logging
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from config import settings

logger = logging.getLogger(__name__)

DB_PATH: Path = settings.output.records_db

# ── DDL ───────────────────────────────────────────────────────
_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS records (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    job_ticket_guid   TEXT    NOT NULL,
    job_ticket_no     TEXT    NOT NULL,         -- JobTicket.No，例如 DS2026022200000017
    rfid_41           TEXT    NOT NULL,         -- 41碼，子資料夾名稱
    status            TEXT    DEFAULT 'pending',-- pending/running/success/failed
    counting_result   TEXT,                     -- 完整字串: "000: 2.15 x 1e6 ~ 3.42 x 1e6, ..."
    synced            INTEGER DEFAULT 0,        -- 0=未回寫DB, 1=已回寫
    focus_dir         TEXT,                     -- 實際執行的圖片路徑
    image_count       INTEGER,
    created_at        TEXT,
    started_at        TEXT,
    finished_at       TEXT,
    error_msg         TEXT
);
"""

_CREATE_INDEX = """
CREATE INDEX IF NOT EXISTS idx_job_ticket_guid
    ON records (job_ticket_guid);
CREATE INDEX IF NOT EXISTS idx_rfid_41
    ON records (rfid_41);
"""


# ── 連線 ──────────────────────────────────────────────────────
@contextmanager
def _get_conn():
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    """建立資料表（啟動時呼叫一次）"""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _get_conn() as conn:
        conn.executescript(_CREATE_TABLE + _CREATE_INDEX)
    logger.info(f"SQLite records DB 初始化完成: {DB_PATH}")


# ── 工具函數 ──────────────────────────────────────────────────
def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ── 公開 API ──────────────────────────────────────────────────

def get_job_status(job_ticket_guid: str) -> str | None:
    """
    查詢某工單的整體狀態（以 job_ticket_guid 為 key）。
    規則：所有列都 success → success
          任一 running → running
          任一 failed  → failed
          其餘         → pending
    回傳 None 表示此工單不存在紀錄。
    """
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT status FROM records WHERE job_ticket_guid = ?",
            (job_ticket_guid,)
        ).fetchall()

    if not rows:
        return None

    statuses = {r["status"] for r in rows}
    if "running" in statuses:
        return "running"
    if "failed" in statuses:
        return "failed"
    if "pending" in statuses:
        return "pending"
    return "success"


def insert_job(job_ticket_guid: str, job_ticket_no: str, focus_items: list[dict]):
    """
    新增一批工單紀錄（pending 狀態）。
    只寫入有實際資料夾的 RFID_41，每個資料夾一列。

    Args:
        job_ticket_guid: 工單 GUID
        job_ticket_no:   工單號碼，例如 DS2026022200000017
        focus_items:     file_service.resolve_focus_dirs() 的回傳值
                         每筆需含: RFID, focus_dir(Path), image_count
    """
    now = _now()
    rows = [
        (
            job_ticket_guid,
            job_ticket_no,
            item["RFID"],
            "pending",
            str(item.get("focus_dir", "")),
            item.get("image_count"),
            now,
        )
        for item in focus_items
    ]
    with _get_conn() as conn:
        conn.executemany(
            """INSERT INTO records
               (job_ticket_guid, job_ticket_no, rfid_41,
                status, focus_dir, image_count, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            rows,
        )
    logger.info(
        f"新增 {len(rows)} 筆 records，"
        f"job_ticket_guid={job_ticket_guid}, job_ticket_no={job_ticket_no}"
    )


def set_running(job_ticket_guid: str, rfid_41: str):
    """標記某瓶開始執行"""
    with _get_conn() as conn:
        conn.execute(
            """UPDATE records SET status='running', started_at=?
               WHERE job_ticket_guid=? AND rfid_41=?""",
            (_now(), job_ticket_guid, rfid_41),
        )


def set_success(job_ticket_guid: str, rfid_41: str, counting_result: str):
    """
    標記某瓶執行成功。
    counting_result 為完整工單結果字串（所有瓶都完成後才呼叫）。
    """
    with _get_conn() as conn:
        conn.execute(
            """UPDATE records
               SET status='success', counting_result=?, finished_at=?
               WHERE job_ticket_guid=? AND rfid_41=?""",
            (counting_result, _now(), job_ticket_guid, rfid_41),
        )


def set_failed(job_ticket_guid: str, rfid_41: str, error_msg: str):
    """標記某瓶執行失敗"""
    with _get_conn() as conn:
        conn.execute(
            """UPDATE records
               SET status='failed', error_msg=?, finished_at=?
               WHERE job_ticket_guid=? AND rfid_41=?""",
            (error_msg, _now(), job_ticket_guid, rfid_41),
        )


def set_all_success(job_ticket_guid: str, counting_result: str):
    """
    所有瓶子都完成後，將整個工單的所有 success 列統一寫入完整 counting_result。
    （set_success 在單瓶完成時標記，此函數在工單全部完成時補寫完整結果）
    """
    with _get_conn() as conn:
        conn.execute(
            """UPDATE records
               SET counting_result=?, synced=0
               WHERE job_ticket_guid=? AND status='success'""",
            (counting_result, job_ticket_guid),
        )
    logger.info(f"工單 {job_ticket_guid} 所有成功列已更新 counting_result")


def set_synced(job_ticket_guid: str):
    """標記工單已回寫 DB"""
    with _get_conn() as conn:
        conn.execute(
            "UPDATE records SET synced=1 WHERE job_ticket_guid=?",
            (job_ticket_guid,),
        )


def get_job_results(job_ticket_guid: str) -> list[dict]:
    """取得某工單所有列的執行結果"""
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM records WHERE job_ticket_guid = ? ORDER BY id",
            (job_ticket_guid,),
        ).fetchall()
    return [dict(r) for r in rows]