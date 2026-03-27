"""
counting_service.py - 細胞計數計算與資料庫回寫

流程（對應每個 track）：
    原始 tracks
        → 過濾 min_track_frames（幀數不足直接排除）
        → 過濾 is_resident_track（最後一個有效 detection 在 SMALL_ROI 內）
        → 計算 min：resident track 數量
        → 計算 max：尺寸超閾值的 track 依 bbox 拆分，累加球體數
        → 乘上 cell_multiplier 轉換為細胞數
        → 格式化為 "XXX: 1.23 x 1e6 ~ 4.56 x 1e6"

資料庫回寫：
    所有資料夾都計算完後，組合字串，UPDATE JobTicket.Track3dCellCount
"""

import json
import logging
from math import ceil
from pathlib import Path

from config import settings

logger = logging.getLogger(__name__)


# ── 幾何工具 ──────────────────────────────────────────────────
def _point_in_roi(cx: float, cy: float, roi: tuple) -> bool:
    """判斷質心是否在 ROI 內，roi = (x, y, w, h)"""
    rx, ry, rw, rh = roi
    return rx <= cx <= rx + rw and ry <= cy <= ry + rh


# ── Track 過濾 ────────────────────────────────────────────────
def _filter_min_frames(tracks: list, min_frames: int) -> list:
    """過濾幀數不足的 track"""
    return [t for t in tracks if len(t["frames"]) >= min_frames]


def _is_resident_track(track_frames: list, small_roi: tuple) -> bool:
    """
    Resident Track 判斷：
    最後一個有 detection 的幀，其質心落在 SMALL_ROI 內 → True
    """
    det_frames = [f for f in track_frames if f["has_detection"]]
    if not det_frames:
        return False
    last = det_frames[-1]
    cx, cy = last["center"]
    return _point_in_roi(cx, cy, small_roi)


def _filter_resident_tracks(tracks: list, small_roi: tuple) -> list:
    """只保留 resident tracks"""
    return [t for t in tracks if _is_resident_track(t["frames"], small_roi)]


# ── 最佳對焦幀 ────────────────────────────────────────────────
def _find_best_focus_frame(frames: list, focus_metric: str) -> dict | None:
    """
    找到對焦分數最高的幀（只考慮 has_detection=True 的幀）。
    focus_metric: 'laplacian' 或 'tenengrad'
    """
    metric_key = f"focus_{focus_metric}"
    det_frames = [f for f in frames if f["has_detection"] and metric_key in f]
    if not det_frames:
        # fallback：第一個有 detection 的幀
        det_frames = [f for f in frames if f["has_detection"]]
        return det_frames[0] if det_frames else None
    return max(det_frames, key=lambda f: f[metric_key])


# ── 拆分計數 ──────────────────────────────────────────────────
def _count_splits(bbox_width: float, bbox_height: float, split_threshold: float) -> int:
    """
    依 bbox 尺寸計算拆分後的球體數量。
    max_edge <= split_threshold → 不拆分，回傳 1
    否則回傳 ceil(w/t) × ceil(h/t)
    """
    max_edge = max(bbox_width, bbox_height)
    if max_edge <= split_threshold:
        return 1
    return ceil(bbox_width / split_threshold) * ceil(bbox_height / split_threshold)


# ── 主計算函數 ────────────────────────────────────────────────
def calculate_count_from_trajectory(trajectory_json_path: Path) -> dict:
    """
    從 trajectory_data.json 計算 min/max 細胞數。

    Returns:
        {
            "min_tracks":  int,   # resident tracks 數（未拆分）
            "max_tracks":  int,   # resident tracks 拆分後球體總數
            "min_cells":   float, # min_tracks × cell_multiplier
            "max_cells":   float, # max_tracks × cell_multiplier
        }
    """
    cfg = settings.counting
    small_roi = cfg.small_roi_tuple
    min_frames = cfg.min_track_frames
    split_threshold = cfg.split_threshold
    focus_metric = cfg.focus_metric
    multiplier = cfg.cell_multiplier

    with open(trajectory_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    raw_tracks = data.get("tracks", [])
    logger.info(f"原始 tracks: {len(raw_tracks)} 條")

    # Step 1: 過濾 min_frames
    tracks = _filter_min_frames(raw_tracks, min_frames)
    logger.info(f"過濾 min_frames({min_frames}) 後: {len(tracks)} 條")

    # Step 2: 過濾 resident tracks
    resident = _filter_resident_tracks(tracks, small_roi)
    logger.info(f"Resident tracks: {len(resident)} 條")

    # Step 3: min = resident 數量
    min_tracks = len(resident)

    # Step 4: max = 每條 resident track 的拆分球體數加總
    max_tracks = 0
    for track in resident:
        best_frame = _find_best_focus_frame(track["frames"], focus_metric)
        if best_frame is None:
            max_tracks += 1
            continue
        bbox = best_frame["bbox"]          # [x, y, w, h]
        bbox_width = float(bbox[2])
        bbox_height = float(bbox[3])
        num_spheres = _count_splits(bbox_width, bbox_height, split_threshold)
        max_tracks += num_spheres

    logger.info(f"計數結果 → min_tracks={min_tracks}, max_tracks={max_tracks}")

    return {
        "min_tracks": min_tracks,
        "max_tracks": max_tracks,
        "min_cells":  min_tracks * multiplier,
        "max_cells":  max_tracks * multiplier,
    }


# ── 格式化 ────────────────────────────────────────────────────
def _format_cell_count(value: float) -> str:
    """
    將細胞數轉換為 'X.XX x 1e6' 格式。
    例：2154300.5 → '2.15 x 1e6'
    """
    in_millions = value / 1e6
    return f"{in_millions:.2f} x 1e6"


def format_counting_result(folder_results: list[dict]) -> str:
    """
    組合所有資料夾的結果為最終字串。

    Args:
        folder_results: List of {
            "folder_id": str,   # RFID_41[-6:-3]，例如 "000"
            "min_cells": float,
            "max_cells": float,
        }
        已按 folder_id 排序。

    Returns:
        "000: 2.15 x 1e6 ~ 3.42 x 1e6, 001: 2.15 x 1e6 ~ 3.42 x 1e6"
    """
    parts = []
    for r in sorted(folder_results, key=lambda x: x["folder_id"]):
        fid = r["folder_id"]
        min_str = _format_cell_count(r["min_cells"])
        max_str = _format_cell_count(r["max_cells"])
        parts.append(f"{fid}: {min_str} ~ {max_str}")
    return ", ".join(parts)
