import logging
from contextlib import contextmanager
import pymssql
from config import settings

logger = logging.getLogger(__name__)

_QUERY_SPECIMEN = """
SELECT [RFID], [RFID_27]
FROM (
    SELECT
        T_JTD.[SpecimenRFIDGUID] AS [SpecimenRFIDGUID],
        T_JTD.[GUID]             AS [JobTicketDetailGUID],
        T_J.[GUID]               AS [JobTicketGUID],
        T_J.[No]                 AS [JobTicketNo],
        T_S.[Id_Front2] + T_S.[Id_End4] + T_S.[Name] + T_S.[BirthDay] + T_S.[Gender] + T_S.[TakeDate] + T_S.[TakeHospital] + T_SR.[PetriDishType] AS [RFID_27],
        T_JTD.[Proportion],
        [dbo].[USF_RtnRFID](T_JTD.[SpecimenRFIDGUID]) AS [RFID]
    FROM [JobTicket] T_J
    LEFT JOIN [JobTicketType]   T_T   ON T_J.[JobTicketTypeGUID] = T_T.[GUID]
    LEFT JOIN [JobProject]      T_P   ON T_J.[JobProjectGUID] = T_P.[GUID]
    LEFT JOIN [CellOrder]       T_C   ON T_P.[CellOrderGUID] = T_C.[GUID]
    LEFT JOIN [SpecimenRFID]    T_SR  ON T_C.[SpecimenRFIDGUID] = T_SR.[GUID]
    LEFT JOIN [Specimen]        T_S   ON T_SR.[SpecimenGUID] = T_S.[GUID]
    LEFT JOIN [JobTicketDetail] T_JTD ON T_J.[GUID] = T_JTD.[JobTicketGUID]
) AS T_Data
WHERE [SpecimenRFIDGUID] IN ({placeholders})
"""

_QUERY_JOB_TICKET_NO = "SELECT [No] FROM [JobTicket] WHERE [GUID] = %s"
_UPDATE_CELL_COUNT = "UPDATE [JobTicket] SET [Track3dCellCount] = %s WHERE [GUID] = %s"

@contextmanager
def _get_connection():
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

def check_connection() -> bool:
    try:
        with _get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
        return True
    except Exception:
        return False

def query_job_ticket_no(job_ticket_guid: str) -> str:
    with _get_connection() as conn:
        with conn.cursor(as_dict=True) as cur:
            cur.execute(_QUERY_JOB_TICKET_NO, (job_ticket_guid,))
            row = cur.fetchone()
    if not row:
        raise ValueError(f"找不到 JobTicketGUID={job_ticket_guid} 對應的工單")
    return row.get("No", "")

def query_specimen_info(specimen_rfid_guids: list[str]) -> list[dict]:
    if not specimen_rfid_guids:
        return []
    placeholders = ", ".join(["%s"] * len(specimen_rfid_guids))
    sql = _QUERY_SPECIMEN.format(placeholders=placeholders)
    with _get_connection() as conn:
        with conn.cursor(as_dict=True) as cur:
            cur.execute(sql, tuple(specimen_rfid_guids))
            rows = cur.fetchall()
    
    seen_rfid_pairs = set()
    result = []
    for row in rows:
        rfid = row.get("RFID", "")
        rfid_27 = row.get("RFID_27", "")
        pair = (rfid, rfid_27)
        if pair not in seen_rfid_pairs:
            seen_rfid_pairs.add(pair)
            result.append({
                "SpecimenRFIDGUID": row.get("SpecimenRFIDGUID", ""),
                "RFID": rfid,
                "RFID_27": rfid_27,
                "JobTicketDetailGUID": row.get("JobTicketDetailGUID", ""),
                "Proportion": row.get("Proportion"),
            })
    return result

def write_cell_count_to_db(job_ticket_guid: str, cell_count_str: str) -> None:
    with _get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(_UPDATE_CELL_COUNT, (cell_count_str, job_ticket_guid))
        conn.commit()
