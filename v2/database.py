"""
db_service.py - SQL Server 查詢服務
- 使用 pymssql 連線
- query_specimen_info: 根據 SpecimenRFIDGUID 查詢 RFID_41、RFID_27
- query_job_ticket_no: 根據 JobTicketGUID 查詢工單號碼(No)
- write_cell_count_to_db: 回寫辨識結果至 JobTicket.Track3dCellCount
"""

import logging
from contextlib import contextmanager

import pymssql

from config import settings

logger = logging.getLogger(__name__)

# ── SQL ───────────────────────────────────────────────────────
_QUERY_SPECIMEN = """
SELECT
    [RFID],
    [RFID_27]
FROM (
    SELECT
        T_JTD.[SpecimenRFIDGUID] AS [SpecimenRFIDGUID],
        T_JTD.[GUID]             AS [JobTicketDetailGUID],
        T_J.[GUID]               AS [JobTicketGUID],
        T_J.[No]                 AS [JobTicketNo],
        -- 組合出 RFID_27 (由身分證、姓名、生日、採檢院所等欄位串接)
        T_S.[Id_Front2] + 
        T_S.[Id_End4]   + 
        T_S.[Name]      + 
        T_S.[BirthDay]  + 
        T_S.[Gender]    + 
        T_S.[TakeDate]  + 
        T_S.[TakeHospital] + 
        T_SR.[PetriDishType]     AS [RFID_27],
        T_JTD.[Proportion],
        -- 呼叫資料庫自訂函數取得完整的完整 RFID 標籤
        [dbo].[USF_RtnRFID](T_JTD.[SpecimenRFIDGUID]) AS [RFID]
    FROM [JobTicket] T_J
    LEFT JOIN [JobTicketType]   T_T   ON T_J.[JobTicketTypeGUID] = T_T.[GUID]
    LEFT JOIN [JobProject]      T_P   ON T_J.[JobProjectGUID] = T_P.[GUID]
    LEFT JOIN [CellOrder]       T_C   ON T_P.[CellOrderGUID] = T_C.[GUID]
    LEFT JOIN [SpecimenRFID]    T_SR  ON T_C.[SpecimenRFIDGUID] = T_SR.[GUID]
    LEFT JOIN [Specimen]        T_S   ON T_SR.[SpecimenGUID] = T_S.[GUID]
    LEFT JOIN [JobTicketDetail] T_JTD ON T_J.[GUID] = T_JTD.[JobTicketGUID]
    LEFT JOIN [SpecimenRFID]    T_SRS ON T_JTD.[SpecimenRFIDGUID] = T_SR.[GUID]
) AS T_Data
WHERE [SpecimenRFIDGUID] IN ({placeholders})
"""

_QUERY_JOB_TICKET_NO = """
SELECT [No]
FROM [JobTicket]
WHERE [GUID] = %s
"""

_UPDATE_CELL_COUNT = """
UPDATE [JobTicket]
SET [Track3dCellCount] = %s
WHERE [GUID] = %s
"""


# ── 連線 context manager ──────────────────────────────────────
@contextmanager
def _get_connection():
    """取得 pymssql 連線（用完自動關閉）"""
    conn = None
    try:
        conn = pymssql.connect(
            server=settings.db.server,
            port=settings.db.port,
            user=settings.db.user,
            password=settings.db.password,
            database=settings.db.name,
            charset="UTF-8",
            timeout=30,
            login_timeout=10,
        )
        yield conn
    except pymssql.Error as e:
        logger.error(f"DB 連線失敗: {e}")
        raise
    finally:
        if conn:
            conn.close()


# ── 公開 API ──────────────────────────────────────────────────
def check_connection() -> bool:
    """測試 DB 是否可連線（供 /health 使用），回傳 True/False"""
    try:
        with _get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
        return True
    except Exception:
        return False


def query_job_ticket_no(job_ticket_guid: str) -> str:
    """
    根據 JobTicketGUID 查詢工單號碼（JobTicket.No）。

    Returns:
        工單號碼字串，例如 "DS2026022200000017"

    Raises:
        ValueError: 查無此工單
        pymssql.Error: DB 查詢失敗
    """
    logger.info(f"查詢 JobTicket.No，GUID={job_ticket_guid}")

    with _get_connection() as conn:
        with conn.cursor(as_dict=True) as cur:
            cur.execute(_QUERY_JOB_TICKET_NO, (job_ticket_guid,))
            row = cur.fetchone()

    if not row:
        raise ValueError(f"找不到 JobTicketGUID={job_ticket_guid} 對應的工單")

    no = row.get("No", "")
    logger.info(f"查詢結果: JobTicket.No={no}")
    return no


def query_specimen_info(specimen_rfid_guids: list[str]) -> list[dict]:
    """
    根據 SpecimenRFIDGUID 列表查詢 RFID_41、RFID_27。
    注意：不含 JobTicketNo，工單號碼由 query_job_ticket_no() 獨立查詢。

    Returns:
        List of dict，每筆包含：
            - SpecimenRFIDGUID
            - RFID      (41碼，子資料夾名稱)
            - RFID_27   (27碼，父資料夾名稱)
            - JobTicketDetailGUID
            - Proportion

    Raises:
        ValueError: 輸入列表為空
        pymssql.Error: DB 查詢失敗
    """
    if not specimen_rfid_guids:
        raise ValueError("specimen_rfid_guids 不可為空")

    placeholders = ", ".join(["%s"] * len(specimen_rfid_guids))
    sql = _QUERY_SPECIMEN.format(placeholders=placeholders)

    logger.info(f"查詢 {len(specimen_rfid_guids)} 筆 SpecimenRFIDGUID")

    with _get_connection() as conn:
        with conn.cursor(as_dict=True) as cur:
            cur.execute(sql, tuple(specimen_rfid_guids))
            rows = cur.fetchall()

    logger.info(f"查詢結果（含重複）: {len(rows)} 筆")

    # 去重：以 (RFID, RFID_27) 為 key，相同組合只保留第一筆
    # 原因：不同 SpecimenRFIDGUID 可能對應相同的實體資料夾（RFID + RFID_27 相同）
    #       若不去重，同一個資料夾會被執行兩次
    seen_rfid_pairs: set = set()
    seen_guids: set = set()     # 僅用於最後的 missing 警告
    result = []
    for row in rows:
        rfid    = row.get("RFID", "")
        rfid_27 = row.get("RFID_27", "")
        guid    = row.get("SpecimenRFIDGUID", "")
        seen_guids.add(guid)

        pair = (rfid, rfid_27)
        if pair in seen_rfid_pairs:
            continue
        seen_rfid_pairs.add(pair)
        result.append({
            "SpecimenRFIDGUID":    guid,
            "RFID":                rfid,
            "RFID_27":             rfid_27,
            "JobTicketDetailGUID": row.get("JobTicketDetailGUID", ""),
            "Proportion":          row.get("Proportion"),
        })

    dup_count = len(rows) - len(result)
    if dup_count:
        logger.info(
            f"去除重複列 {dup_count} 筆（依 RFID+RFID_27），"
            f"保留 {len(result)} 筆唯一記錄"
        )

    missing = set(specimen_rfid_guids) - seen_guids
    if missing:
        logger.warning(f"以下 GUID 在 DB 中無對應資料: {missing}")

    return result


def write_cell_count_to_db(job_ticket_guid: str, cell_count_str: str) -> None:
    """
    將辨識結果回寫至 JobTicket.Track3dCellCount。

    Args:
        job_ticket_guid: 工單 GUID
        cell_count_str:  格式化結果，例如 "000: 2.15 x 1e6 ~ 3.42 x 1e6, 002: ..."
    """
    logger.info(f"回寫 DB: JobTicketGUID={job_ticket_guid}, Track3dCellCount={cell_count_str}")

    with _get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(_UPDATE_CELL_COUNT, (cell_count_str, job_ticket_guid))
        conn.commit()

    logger.info(f"DB 回寫完成: {job_ticket_guid}")