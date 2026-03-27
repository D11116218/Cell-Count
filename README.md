# 細胞追蹤系統

基於全局分數排序貪心匹配算法的高精度細胞追蹤系統，支援 REST API 自動化辨識流程。

## 目錄

- [系統架構](#系統架構)
- [安裝需求](#安裝需求)
- [專案結構](#專案結構)
- [快速開始](#快速開始)
- [API 說明](#api-說明)
- [設定參數](#設定參數)
- [辨識流程](#辨識流程)
- [細胞計數邏輯](#細胞計數邏輯)
- [輸出檔案](#輸出檔案)
- [故障排除](#故障排除)

---

## 系統架構

```
POST /query
    │
    ├─ 1. SQL Server 查詢 SpecimenRFIDGUID → RFID_41 + RFID_27
    ├─ 2. SQL Server 查詢 JobTicketGUID → JobTicket.No（工單號碼）
    ├─ 3. 組合實體路徑：{mount_point}/{RFID_27}/{JobTicketNo}_DispensingAOI/{RFID_41}/Focus/
    ├─ 4. 過濾出實際存在且有圖片的資料夾（每個資料夾 = 一瓶）
    ├─ 5. 圖片序號過濾：排除非連續序號的多餘圖片
    ├─ 6. 寫入本地 SQLite（pending）
    └─ 7. 丟入任務佇列，立刻回傳 202

背景執行（每瓶）：
    RF-DETR 分割 → EfficientNet 特徵提取 → 貪心匹配追蹤
    → 軌跡拆分修正 → 計算細胞數量
    → 所有瓶完成後回寫 SQL Server Track3dCellCount
```

**大圖推論流程（每張圖片）：**
1. 依 `crop_region` 裁切後切成 12 張 tile（4×3），tile 間有 overlap 區域
2. RF-DETR Segmentation：輸入小圖，輸出細胞 mask
3. 各 tile 座標映射回大圖，overlap 區域重複 detection 去重合併
4. Fine-tuned EfficientNet 提取每個 detection 的 256-d embedding 特徵
5. Farneback 光流預測每個 track 的下一幀位置
6. 距離分數（30%）× 外觀分數（70%）計算總分
7. 三重閾值過濾（總分 / 距離分數 / 外觀分數）
8. 全局排序，貪心匹配（最高分優先）

---

## 安裝需求

```bash
pip install -r requirements.txt
```

**主要依賴：**
- `fastapi` / `uvicorn` — API 框架
- `pymssql` — SQL Server 連線
- `torch` / `torchvision` — 模型推論
- `opencv-python` / `numpy` / `scipy` — 影像處理

**模型權重：**
```
v2\segmentation_model.pth        # RF-DETR 分割模型
v2\embedding_model_256.pth       # Fine-tuned EfficientNet（256-d embedding）
```

---

## 專案結構

```
project/
├── cell_tracker_full_v2.py   # 主追蹤程式（CellTrackerTiled）
├── api_service.py            # FastAPI + 非同步任務管理
├── database.py               # SQL Server 查詢與回寫
├── file_service.py           # 實體路徑比對、圖片序號過濾
├── counting_service.py       # 細胞計數計算
├── records.py                # SQLite 本地執行紀錄
├── config.py                 # 設定載入（config.yaml + .env）
├── config.yaml               # 非敏感參數（可進版控）
├── .env                      # 敏感參數（DB 密碼、IP，不進版控）
├── logger.py                 # Logging 初始化
├── requirements.txt
├── records.db                # SQLite（執行時自動建立）
├── logs/app.log              # Log 檔（執行時自動建立）
└── outputs/                  # 辨識結果（執行時自動建立）
    └── {JobTicketGUID}/
        └── {RFID_41}/
            ├── trajectory_data.json
            ├── matching_records.json
            └── trajectory_frames/   # skip_2d_viz: false 時產生
```

---

## 快速開始

### 1. 設定環境變數

複製 `.env.example` 為 `.env` 並填入：

```env
DB_SERVER=192.168.x.x
DB_PORT=1433
DB_USER=your_user
DB_PASSWORD=your_password
DB_NAME=your_database
STORAGE_MOUNT_POINT=Z:\          # Windows: UNC 或掛載磁碟機
                                  # Linux:   /mnt/images
```

### 2. 調整 config.yaml

重點確認：
- `storage.smb_mount_point`：圖片儲存根路徑
- `api.max_concurrent_tasks`：同時執行瓶數（依 GPU 記憶體調整）
- `tracker.crop_region`：裁切區域（需與拍攝設定一致）

### 3. 啟動 API

```bash
python api_service.py
```

或使用 uvicorn：

```bash
uvicorn api_service:app --host 0.0.0.0 --port 8000
```

---

## API 說明

### `GET /health` — 健康檢查

```json
{
  "version": "2.2.0",
  "status": "healthy",
  "timestamp": "2026-03-13T10:00:00Z",
  "details": {
    "database": "connected",
    "model_loaded": false,
    "active_tasks": 0
  }
}
```

### `POST /query` — 送出辨識工單

**Request：**
```json
{
  "JobTicketGUID": "...",
  "SpecimenRFIDGUID": [
    "...",
    "..."
  ]
}
```

**Response（立即回傳，背景執行）：**
```json
{
  "message": "處理成功",
  "status": "success",
  "JobTicketGUID": "..."
}
```

**重複請求處理：**

| 工單狀態 | 行為 |
|----------|------|
| `running` | 回傳 409，拒絕重複送出 |
| `success` | 直接回傳成功（不重新執行） |
| `failed` / 不存在 | 重新排隊執行 |

**辨識完成後**，系統自動將結果回寫至 SQL Server：
```
UPDATE [JobTicket] SET [Track3dCellCount] = '000: 2.15 x 1e6 ~ 3.42 x 1e6, 002: 1.89 x 1e6 ~ 2.76 x 1e6'
WHERE [GUID] = 'AB755259-...'
```

---

## 設定參數

所有非敏感參數集中於 `config.yaml`：

### `storage`
| 參數 | 說明 |
|------|------|
| `smb_mount_point` | 圖片儲存根路徑（Windows 磁碟機 / Linux 掛載點） |
| `aoi_suffix` | 工單資料夾後綴，固定為 `_DispensingAOI` |
| `focus_subdir` | 圖片所在子資料夾，固定為 `Focus` |

### `counting` — 細胞計數
| 參數 | 預設值 | 說明 |
|------|--------|------|
| `small_roi` | `240,244,2100,1560` | Resident track 判斷用 ROI（x,y,w,h） |
| `min_track_frames` | `3` | 幀數不足的 track 直接排除 |
| `split_threshold` | `25` | bbox 邊長超過此值時拆分（px） |
| `focus_metric` | `laplacian` | 最佳對焦幀依據：`laplacian` / `tenengrad` |
| `cell_multiplier` | `3772.25` | track 數量轉換為細胞數的倍數 |

### `tracker` — 追蹤器
| 參數 | 預設值 | 說明 |
|------|--------|------|
| `conf_threshold` | `0.2` | RF-DETR 偵測信心閾值 |
| `crop_region` | `160,164,2260,1720` | 裁切區域（x,y,w,h） |
| `tile_size` | `640` | Tile 大小（px） |
| `overlap` | `100` | Tile 重疊區域（px） |
| `merge_method` | `overlap` | 去重方法：`overlap` / `greedy` / `nms` |
| `match_score_threshold` | `62` | 總分閾值（0-100） |
| `min_distance_score` | `45` | 距離分數閾值 |
| `min_appearance_score` | `50` | 外觀分數閾值 |
| `search_radius` | `80` | 搜尋半徑（px） |
| `max_missing_frames` | `3` | 最大遺失幀數 |
| `stationary_threshold` | `4` | 靜止閾值（px） |
| `skip_split` | `false` | 是否跳過軌跡拆分修正 |
| `skip_2d_viz` | `true` | 是否跳過 2D 視覺化輸出（JPG） |

### `api`
| 參數 | 預設值 | 說明 |
|------|--------|------|
| `host` | `0.0.0.0` | 監聽位址 |
| `port` | `8100` | 監聽埠 |
| `max_concurrent_tasks` | `1` | 同時最多幾瓶跑 GPU 推論 |

---

## 辨識流程

### 路徑組合規則

```
{mount_point}\{RFID_27}\{JobTicketNo}_DispensingAOI\{RFID_41}\Focus\*.jpg
```

範例：
```
Z:\A11111DS222026AKM2026AKC00T\DS2026011900000160_DispensingAOI\
    A11111DS222026AKM2026AKC00TG2026BLB034005\Focus\
```

### 圖片序號過濾

`Focus` 資料夾內可能存在多餘圖片，系統依以下規則自動過濾：

**檔名格式：**
```
{代號}_{物件類型}_{MMDD}_{hhmmss}_{點位}_{序號}_{非固定值}.jpg
```

**過濾邏輯：**
1. 依 `MMDD+hhmmss` 排序（時間舊→新）
2. 從第一張開始，檢查 `{序號}`（index 5）是否遞增
3. `序號 ≤ 前一張序號` 時停止，後續圖片不納入辨識

範例：
```
DS222026AK_B_0228_154632_9_1_0.jpg   ← 序號 1，起點
DS222026AK_B_0228_154800_9_2_0.jpg   ← 序號 2，遞增 ✓
...
DS222026AK_B_0228_154925_9_89_0.jpg  ← 序號 89，遞增 ✓
DS222026AK_B_0228_154927_9_1_23.jpg  ← 序號 1，非遞增，停止 ✗
```

### 去重規則

`SpecimenRFIDGUID` 查詢結果以 `(RFID_41, RFID_27)` 組合去重，避免相同實體資料夾被重複執行。

---

## 細胞計數邏輯

每個實際存在的 `RFID_41` 資料夾辨識完成後，依序執行：

### 1. 幀數過濾
```
track.幀數 < min_track_frames (預設 3) → 排除
```

### 2. Resident Track 判斷
```
最後一個有 detection 的幀，其質心落在 small_roi 內 → Resident Track
```

### 3. 計算範圍

- **min**：Resident tracks 數量（不拆分）
- **max**：每條 Resident track 取最佳對焦幀的 bbox，依以下公式計算拆分數後加總：
  ```
  max_edge = max(bbox_w, bbox_h)
  若 max_edge <= split_threshold：不拆分（計 1）
  否則：ceil(bbox_w / threshold) × ceil(bbox_h / threshold)
  ```

### 4. 轉換為細胞數
```
細胞數 = track 數 × cell_multiplier (3772.25)
```

### 5. 回寫格式

所有瓶子完成後組合為一個字串，寫入 `JobTicket.Track3dCellCount`：
```
000: 2.15 x 1e6 ~ 3.42 x 1e6, 002: 1.89 x 1e6 ~ 2.76 x 1e6
```
- 資料夾編號取自 `RFID_41[-6:-3]`
- 兩列 records（對應兩個 RFID_41）的 `counting_result` 填入相同完整字串

---

## 輸出檔案

```
outputs/{JobTicketGUID}/{RFID_41}/
├── trajectory_data.json      # 軌跡數據（中心點、bbox、對焦分數、mask）
├── matching_records.json     # 詳細匹配記錄（候選、分數）
└── trajectory_frames/        # 2D 視覺化（skip_2d_viz: false 時產生）
    ├── frame_0000.jpg
    ├── frame_0001.jpg
    └── ...
```

**本地 SQLite（records.db）：**

| 欄位 | 說明 |
|------|------|
| `job_ticket_guid` | 工單 GUID |
| `job_ticket_no` | 工單號碼（如 DS2026011900000160） |
| `rfid_41` | 資料夾名稱（41 碼） |
| `status` | `pending` / `running` / `success` / `failed` |
| `counting_result` | 完整計數結果字串 |
| `synced` | 是否已回寫 SQL Server |
| `focus_dir` | 實際執行的圖片路徑 |
| `image_count` | 過濾後有效圖片數量 |

---

## 故障排除

**Q: 沒有 `trajectory_frames` 資料夾產生**  
A: 檢查 `config.yaml` 中 `tracker.skip_2d_viz` 是否為 `false`，且確認 `api_service.py` 有呼叫 `save_trajectory_visualization`。

**Q: RF-DETR 模型載入失敗**  
A: 確認 `weights/rfdetr_seg.pth` 路徑正確，並檢查 CUDA 是否可用（`torch.cuda.is_available()`）。

---

**最後更新**：2026-03-13