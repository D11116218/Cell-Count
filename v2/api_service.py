"""
api_service.py - FastAPI 服務 + 非同步任務管理

端點:
    GET  /health  — 健康檢查
    POST /query   — 送出辨識工單（非同步處理）

任務管理:
    - asyncio.Queue 管理待執行工單佇列
    - ThreadPoolExecutor 執行追蹤（避免 blocking event loop）
    - 模型採延遲載入策略：有任務時載入，idle 時釋放 GPU
    - max_concurrent_tasks：以單瓶（Focus 資料夾）為單位限制同時執行數
"""

import asyncio
import logging
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import httpx
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, field_validator

import records
from config import settings
from counting_service import calculate_count_from_trajectory, format_counting_result
from database import (
    check_connection,
    query_job_ticket_no,
    query_specimen_info,
    write_cell_count_to_db,
)
from file_service import resolve_focus_dirs
from logger import setup_logging

# ── 初始化 logging────────
setup_logging()
logger = logging.getLogger(__name__)

# ── 任務佇列與狀態 ────────────────────────────────────────────
_task_queue: asyncio.Queue = asyncio.Queue()
_active_tasks: int = 0          # 正在執行中的「單瓶」任務數

# max_concurrent_tasks = 同時最多幾瓶在跑追蹤
_executor = ThreadPoolExecutor(max_workers=settings.api.max_concurrent_tasks)

# asyncio 物件在 lifespan 中建立（確保在 event loop 內）
_task_semaphore: asyncio.Semaphore | None = None

# ── 模型 singleton ────────────────────────────────────────────
_model_ref_count: int = 0
_tracker_model = None
_model_lock: asyncio.Lock | None = None


# ── Pydantic schemas ──────────────────────────────────────────
class QueryRequest(BaseModel):
    JobTicketGUID: str
    SpecimenRFIDGUID: list[str]

    @field_validator("JobTicketGUID")
    @classmethod
    def guid_not_empty(cls, v):
        if not v or not v.strip():
            raise ValueError("JobTicketGUID 不可為空")
        return v.strip()

    @field_validator("SpecimenRFIDGUID")
    @classmethod
    def guids_not_empty(cls, v):
        if not v:
            raise ValueError("SpecimenRFIDGUID 列表不可為空")
        return [g.strip() for g in v if g.strip()]


class QueryResponse(BaseModel):
    message: str
    status: str
    JobTicketGUID: str


class HealthResponse(BaseModel):
    version: str
    status: str
    timestamp: str
    details: dict


# ── 模型管理 ──────────────────────────────────────────────────
async def _acquire_model():
    """引用計數 +1；若模型尚未載入則在背景 thread 載入"""
    global _model_ref_count, _tracker_model
    async with _model_lock:
        _model_ref_count += 1
        if _tracker_model is None:
            logger.info("載入 RF-DETR 模型中...")
            loop = asyncio.get_event_loop()
            _tracker_model = await loop.run_in_executor(_executor, _load_model)
            logger.info("RF-DETR 模型載入完成")
    return _tracker_model


async def _release_model():
    """引用計數 -1；降至 0 時釋放 GPU 記憶體"""
    global _model_ref_count, _tracker_model
    async with _model_lock:
        _model_ref_count = max(0, _model_ref_count - 1)
        if _model_ref_count == 0 and _tracker_model is not None:
            logger.info("所有任務完成，釋放模型 GPU 記憶體")
            del _tracker_model
            _tracker_model = None
            torch.cuda.empty_cache()


def _load_model():
    """實際載入 RF-DETR 模型（在 executor thread 執行）"""
    from rfdetr import RFDETRSegPreview
    model = RFDETRSegPreview(pretrain_weights=str(settings.model.rfdetr_path))
    model.optimize_for_inference(batch_size=12)
    return model


# ── 追蹤執行（在 executor thread 中執行）────────────────────
def _run_tracking(focus_item: dict, output_dir: Path, model) -> dict:
    """
    對單一 Focus 資料夾執行完整追蹤流程。

    Returns:
        {
            "folder_id": str,   # RFID_41[-6:-3]
            "min_cells": float,
            "max_cells": float,
            "counting_result": str,  # 單瓶格式化字串，供 records 存檔
        }
    """
    from cell_tracker_full_v2 import CellTrackerTiled

    cfg = settings.tracker
    focus_dir = focus_item["focus_dir"]
    rfid = focus_item["RFID"]
    folder_id = rfid[-6:-3]      # RFID_41[-6:-3] 取資料夾編號

    item_output = output_dir / rfid
    item_output.mkdir(parents=True, exist_ok=True)

    logger.info(f"開始追蹤: {focus_dir}")

    tracker = CellTrackerTiled(
        image_dir=str(focus_dir),
        model_path=settings.model.rfdetr_path,
        conf_threshold=cfg.conf_threshold,
        crop_region=cfg.crop_region_tuple,
        tile_size=cfg.tile_size,
        overlap=cfg.overlap,
    )
    # 複用已載入的模型
    tracker.model = model

    # 覆蓋 image_files：使用 file_service 過濾後的清單
    filtered_files = focus_item.get("image_files")
    if filtered_files:
        tracker.image_files = filtered_files
        logger.info(f"套用過濾圖片清單: {len(filtered_files)} 張")
    else:
        logger.warning("focus_item 無 image_files，使用 tracker 原始掃描結果")

    tracker.detect_all_frames(
        merge_method=cfg.merge_method,
        merge_iou_threshold=cfg.merge_iou_threshold,
        merge_dist_threshold=cfg.merge_dist_threshold,
        save_frame_json=False,
        output_dir=str(item_output),
    )

    tracker.track_all_frames(
        match_score_threshold=cfg.match_score_threshold,
        min_distance_score=cfg.min_distance_score,
        min_appearance_score=cfg.min_appearance_score,
        max_missing_frames=cfg.max_missing_frames,
        search_radius=cfg.search_radius,
        stationary_threshold=cfg.stationary_threshold,
    )

    if not cfg.skip_split:
        tracker.split_mismatched_tracks(
            min_track_frames=cfg.split_min_track_frames,
            min_segment_frames=cfg.split_min_segment_frames,
            peak_prominence_ratio=cfg.split_peak_prominence,
            cs_confirm_frames=cfg.split_cs_confirm,
        )

    trajectory_path = item_output / "trajectory_data.json"
    tracker.save_trajectory_data(trajectory_path)
    tracker.save_matching_records(item_output / "matching_records.json")
    
    if not cfg.skip_2d_viz:
        frames_dir = item_output / "trajectory_frames"
        tracker.save_trajectory_visualization(output_dir=str(frames_dir))

    # 計算細胞數量
    count_stats = calculate_count_from_trajectory(trajectory_path)
    min_cells = count_stats["min_cells"]
    max_cells = count_stats["max_cells"]

    # 單瓶格式化（供 records 存檔用）
    from counting_service import _format_cell_count
    counting_result = (
        f"{folder_id}: {_format_cell_count(min_cells)} ~ {_format_cell_count(max_cells)}"
    )

    logger.info(f"追蹤完成: {rfid} ({folder_id}) → {counting_result}")
    return {
        "folder_id":      folder_id,
        "min_cells":      min_cells,
        "max_cells":      max_cells,
        "counting_result": counting_result,
    }


# ── 單瓶任務執行────────────────────────
async def _process_single_specimen(
    job_ticket_guid: str,
    item: dict,
    output_dir: Path,
    model,
) -> dict | None:
    """
    執行單瓶追蹤，受 semaphore 限制同時執行數。
    成功回傳 folder_result dict（含 folder_id/min_cells/max_cells），失敗回傳 None。
    """
    global _active_tasks
    rfid_41 = item["RFID"]

    async with _task_semaphore:
        _active_tasks += 1
        records.set_running(job_ticket_guid, rfid_41)
        loop = asyncio.get_event_loop()
        try:
            result = await loop.run_in_executor(
                _executor, _run_tracking, item, output_dir, model
            )
            # counting_result 先暫填單瓶結果；全部完成後由 set_all_success 覆寫完整字串
            records.set_success(job_ticket_guid, rfid_41, result["counting_result"])
            logger.info(f"[{job_ticket_guid}] RFID_41={rfid_41} 完成: {result['counting_result']}")
            return result
        except Exception as e:
            logger.error(
                f"[{job_ticket_guid}] RFID_41={rfid_41} 執行失敗:\n{traceback.format_exc()}"
            )
            records.set_failed(job_ticket_guid, rfid_41, str(e))
            return None
        finally:
            _active_tasks -= 1


# ── 工單任務執行（所有瓶子並發，但受 semaphore 限流）────────
async def _process_job(
    job_ticket_guid: str,
    job_ticket_no: str,
    focus_items: list[dict],
    forward_payload: dict,
):
    """
    一個工單的所有 specimen 並發執行，
    實際同時跑的瓶數由 semaphore（max_concurrent_tasks）控制。
    所有瓶子完成後，組合完整結果字串，回寫 SQL Server 並更新本地 records。
    執行完畢後（不論成敗）才轉發請求至 5092。
    """
    output_dir = settings.output.base_dir / job_ticket_guid
    output_dir.mkdir(parents=True, exist_ok=True)

    model = await _acquire_model()
    try:
        tasks = [
            _process_single_specimen(job_ticket_guid, item, output_dir, model)
            for item in focus_items
        ]
        results = await asyncio.gather(*tasks)

        # 過濾成功的結果（失敗的為 None）
        folder_results = [r for r in results if r is not None]

        if folder_results:
            # 組合所有瓶的完整結果字串
            cell_count_str = format_counting_result(folder_results)

            # 回寫 SQL Server
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                _executor,
                write_cell_count_to_db,
                job_ticket_guid,
                cell_count_str,
            )
            logger.info(f"工單 {job_ticket_guid} 回寫 DB 完成: {cell_count_str}")

            # 更新本地 records：所有成功列寫入完整字串，標記已同步
            records.set_all_success(job_ticket_guid, cell_count_str)
            records.set_synced(job_ticket_guid)
        else:
            logger.warning(f"工單 {job_ticket_guid} 所有瓶子均失敗，跳過 DB 回寫")

    finally:
        await _release_model()
        logger.info(f"工單 {job_ticket_guid} 全部處理完畢")
        # 辨識完全結束後才轉發，確保不與本服務搶資源
        await _forward_to_5092(forward_payload)


# ── 任務佇列 worker ───────────────────────────────────────────
async def _queue_worker():
    """背景常駐 worker，從佇列取出工單依序啟動"""
    while True:
        job_ticket_guid, job_ticket_no, focus_items, forward_payload = await _task_queue.get()
        try:
            await _process_job(job_ticket_guid, job_ticket_no, focus_items, forward_payload)
        except Exception:
            logger.error(
                f"worker 執行 {job_ticket_guid} 時發生未預期錯誤:\n"
                f"{traceback.format_exc()}"
            )
        finally:
            _task_queue.task_done()


# ── FastAPI lifespan（取代已棄用的 on_event）────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global _task_semaphore, _model_lock

    # ── startup ──────────────────────────────────────────────
    logger.info("API 服務啟動中...")
    _task_semaphore = asyncio.Semaphore(settings.api.max_concurrent_tasks)
    _model_lock = asyncio.Lock()
    settings.validate()
    records.init_db()
    worker_task = asyncio.create_task(_queue_worker())
    logger.info(
        f"API 服務啟動完成（max_concurrent_tasks={settings.api.max_concurrent_tasks}，"
        f"以單瓶為單位）"
    )

    yield   # ← 應用程式運行中

    # ── shutdown ─────────────────────────────────────────────
    logger.info("API 服務關閉，等待執行中任務完成...")
    worker_task.cancel()
    _executor.shutdown(wait=True)


app = FastAPI(title="Cell Tracker API", version="1.0.0", lifespan=lifespan)

# ── 轉發 helper ───────────────────────────────────────────────

async def _forward_to_5092(payload: dict):
    """
    將相同的 query 請求轉發到本機 cell-count-api。
    無論成功或失敗都只記錄 log，不影響主流程。
    """
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(settings.api.forward_url, json=payload)
        logger.info(f"轉發完成，回應狀態碼: {resp.status_code}")
    except Exception:
        logger.warning(f"轉發失敗:\n{traceback.format_exc()}")


# ── 端點 ──────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse)
async def health():
    db_ok = check_connection()
    return HealthResponse(
        version=settings.api.version,
        status="healthy" if db_ok else "degraded",
        timestamp=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        details={
            "database":     "connected" if db_ok else "disconnected",
            "model_loaded": _tracker_model is not None,
            "active_tasks": _active_tasks,
        },
    )


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    job_guid = req.JobTicketGUID
    specimen_guids = req.SpecimenRFIDGUID

    # 保留原始 payload 供轉發使用（格式與來源請求完全一致）
    forward_payload = req.model_dump()

    # ── 重複請求處理 ──────────────────────────────────────────
    existing_status = records.get_job_status(job_guid)
    if existing_status == "running":
        # 正在執行中：本服務還在跑，不轉發（等跑完才由 _process_job 轉發）
        raise HTTPException(
            status_code=409,
            detail=f"工單 {job_guid} 正在執行中，請勿重複送出",
        )
    if existing_status == "success":
        # 已執行完成（無需辨識）：立刻轉發
        logger.info(f"工單 {job_guid} 已成功執行過，直接回傳")
        asyncio.create_task(_forward_to_5092(forward_payload))
        return QueryResponse(
            message="工單已執行完成",
            status="success",
            JobTicketGUID=job_guid,
        )
    # failed 或 None → 重新排隊執行

    # ── DB 查詢：SpecimenRFIDGUID → RFID_41 + RFID_27 ───────
    try:
        db_rows = query_specimen_info(specimen_guids)
    except Exception as e:
        logger.error(f"SpecimenRFID 查詢失敗: {e}")
        # 排隊失敗（DB 壞掉）：立刻轉發
        asyncio.create_task(_forward_to_5092(forward_payload))
        raise HTTPException(status_code=503, detail=f"資料庫查詢失敗: {e}")

    if not db_rows:
        # 排隊失敗（查無資料）：立刻轉發
        asyncio.create_task(_forward_to_5092(forward_payload))
        raise HTTPException(status_code=404, detail="找不到對應的 SpecimenRFIDGUID 資料")

    # ── DB 查詢：JobTicketGUID → JobTicket.No ─────────────────
    try:
        job_ticket_no = query_job_ticket_no(job_guid)
    except ValueError as e:
        # 排隊失敗（查無工單）：立刻轉發
        asyncio.create_task(_forward_to_5092(forward_payload))
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"JobTicket.No 查詢失敗: {e}")
        # 排隊失敗（DB 壞掉）：立刻轉發
        asyncio.create_task(_forward_to_5092(forward_payload))
        raise HTTPException(status_code=503, detail=f"資料庫查詢失敗: {e}")

    # ── 路徑驗證 ──────────────────────────────────────────────
    focus_items = resolve_focus_dirs(db_rows, job_ticket_no)
    if not focus_items:
        # 排隊失敗（路徑問題）：立刻轉發
        asyncio.create_task(_forward_to_5092(forward_payload))
        raise HTTPException(
            status_code=404,
            detail="所有 RFID_41 對應的實體路徑均不存在或無圖片",
        )

    # ── 寫入 pending 紀錄（只寫有實際路徑的 RFID_41）────────
    records.insert_job(job_guid, job_ticket_no, focus_items)

    # ── 丟入佇列，立刻回傳；轉發由 _process_job 完成後觸發 ──
    await _task_queue.put((job_guid, job_ticket_no, focus_items, forward_payload))
    logger.info(f"工單 {job_guid} ({job_ticket_no}) 已加入佇列，{len(focus_items)} 瓶待處理")

    return QueryResponse(message="處理成功", status="success", JobTicketGUID=job_guid)


# ── 啟動入口 ──────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run(
        "api_service:app",
        host=settings.api.host,
        port=settings.api.port,
        reload=False,
    )
