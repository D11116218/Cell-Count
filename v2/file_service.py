"""
file_service.py - 實體路徑比對與驗證服務

路徑結構：
  {mount_point}/{RFID_27}/{job_ticket_no}_DispensingAOI/{RFID_41}/Focus/

流程：
  1. 組建 DispensingAOI 目錄路徑（使用獨立查詢的 job_ticket_no）
  2. 掃描該目錄下所有子資料夾
  3. 與 DB 查到的 RFID_41 列表交叉比對
  4. 回傳實際存在且匹配的 Focus 資料夾路徑
"""

import logging
from pathlib import Path

from config import settings

logger = logging.getLogger(__name__)


def resolve_focus_dirs(db_rows: list[dict], job_ticket_no: str) -> list[dict]:
    """
    將 DB 查詢結果比對實體路徑，回傳可執行追蹤的 Focus 資料夾清單。

    Args:
        db_rows:        db_service.query_specimen_info() 的回傳值
                        每筆需包含: RFID_27, RFID(41碼)
        job_ticket_no:  由 db_service.query_job_ticket_no() 獨立查詢的工單號碼

    Returns:
        List of dict，每筆包含：
            - RFID          (41碼)
            - RFID_27
            - job_ticket_no
            - focus_dir     (Path) ← 主程式 image_dir 參數直接用這個
            - image_count   (int)

        只回傳實體路徑存在的項目，不存在的記 warning 並跳過。
    """
    if not db_rows or not job_ticket_no:
        return []

    results = []
    mount = Path(settings.storage.mount_point)
    aoi_suffix = settings.storage.aoi_suffix        # "_DispensingAOI"
    focus_subdir = settings.storage.focus_subdir    # "Focus"

    # 按 RFID_27 分組，避免重複掃描同一個 DispensingAOI 資料夾
    # （同一工單下所有 RFID_41 共用相同的 RFID_27 和 job_ticket_no）
    rfid27_map: dict[str, list[dict]] = {}
    for row in db_rows:
        rfid_27 = row.get("RFID_27", "")
        rfid_41 = row.get("RFID", "")

        if not rfid_27 or not rfid_41:
            logger.warning(
                f"RFID_27 或 RFID_41 為空，跳過 "
                f"(RFID_27={rfid_27!r}, RFID_41={rfid_41!r})"
            )
            continue

        rfid27_map.setdefault(rfid_27, []).append(row)

    for rfid_27, rows in rfid27_map.items():
        aoi_dir = mount / rfid_27 / f"{job_ticket_no}{aoi_suffix}"

        # ── 1. 確認 DispensingAOI 資料夾存在 ─────────────────
        if not aoi_dir.exists():
            logger.warning(f"DispensingAOI 資料夾不存在: {aoi_dir}")
            continue

        # ── 2. 掃描子資料夾（RFID_41 層級）─────────────────────
        existing_subdirs = {
            d.name: d
            for d in aoi_dir.iterdir()
            if d.is_dir()
        }
        logger.debug(f"{aoi_dir.name} 掃描到 {len(existing_subdirs)} 個子資料夾")

        # ── 3. 交叉比對 ──────────────────────────────────────
        for row in rows:
            rfid_41 = row["RFID"]

            if rfid_41 not in existing_subdirs:
                logger.warning(f"RFID_41 子資料夾不存在於硬碟: {aoi_dir / rfid_41}")
                continue

            # ── 4. 確認 Focus 子資料夾存在並有圖片 ──────────
            focus_dir = existing_subdirs[rfid_41] / focus_subdir
            if not focus_dir.exists():
                logger.warning(f"Focus 資料夾不存在: {focus_dir}")
                continue

            image_files = _scan_images(focus_dir)
            if not image_files:
                logger.warning(f"Focus 資料夾內無圖片: {focus_dir}")
                continue

            logger.info(f"✓ 驗證通過: {focus_dir} ({len(image_files)} 張圖片)")
            results.append({
                "RFID":          rfid_41,
                "RFID_27":       rfid_27,
                "job_ticket_no": job_ticket_no,
                "focus_dir":     focus_dir,
                "image_files":   image_files,   # 過濾後的圖片清單（Path list）
                "image_count":   len(image_files),
            })

    logger.info(
        f"路徑比對完成: {len(db_rows)} 筆 DB 資料 → {len(results)} 筆通過驗證"
    )
    return results


def _parse_sort_key(path: Path) -> tuple:
    """
    從檔名解析排序 key。
    檔名格式：{代號}_{物件類型}_{MMDD}_{hhmmss}_{點位}_{序號}_{非固定值}.jpg
    排序依據：(MMDD+hhmmss 組合時間字串, 序號)
    若檔名格式不符，回傳 ('', 0) 排到最前面（不影響後續過濾）。
    """
    stem = path.stem   # 去掉副檔名
    parts = stem.split("_")
    try:
        time_key = parts[2] + parts[3]   # MMDD + hhmmss → 例如 "0228154632"
        seq      = int(parts[5])          # 序號
        return (time_key, seq)
    except (IndexError, ValueError):
        logger.warning(f"檔名格式不符，無法解析排序 key: {path.name}")
        return ("", 0)


def _scan_images(directory: Path) -> list[Path]:
    """
    掃描資料夾內的圖片檔案，過濾出有效的連續序號圖片。

    流程：
      1. 依 (MMDD+hhmmss, 序號) 排序（時間舊→新，同時間依序號）
      2. 從第一張開始，依序檢查序號是否遞增（current > prev）
      3. 序號 ≤ 前一張序號時停止，後面的圖片不納入清單
    """
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
    all_files = [
        f for f in directory.iterdir()
        if f.is_file() and f.suffix.lower() in extensions
    ]

    if not all_files:
        return []

    # 依時間+序號排序
    all_files.sort(key=_parse_sort_key)

    # 遞增過濾
    valid_files = [all_files[0]]
    prev_seq = _parse_sort_key(all_files[0])[1]

    for f in all_files[1:]:
        _, curr_seq = _parse_sort_key(f)
        if curr_seq > prev_seq:
            valid_files.append(f)
            prev_seq = curr_seq
        else:
            logger.info(
                f"序號不遞增，停止掃描 "
                f"(prev={prev_seq}, curr={curr_seq}, 檔案={f.name})"
            )
            break

    excluded = len(all_files) - len(valid_files)
    if excluded:
        logger.info(
            f"{directory.name}: 共 {len(all_files)} 張，"
            f"過濾後保留 {len(valid_files)} 張（排除 {excluded} 張）"
        )

    return valid_files
    