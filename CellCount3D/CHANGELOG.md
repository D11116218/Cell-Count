# 更新紀錄 (Changelog)



## v2.2.1

### 新增
- 新增 轉發API 服務：
  - _FORWARD_URL = "http://127.0.0.1:5092/query" (Omar細胞計數服務)

### 調整
- 將連線資料庫欄位從 CellCount 改為 Track3dCellCount

---


## v2.2.0

### 新增
- 新增 API 服務：
  - `GET /health`：系統健康檢查。
  - `POST /query`：辨識+計數。

---

## v2.1.0

### 新增
- 增加前焦 / 後焦處理機制。

### 調整
- 將 pixel mask 改為 polygon mask。

### 效能優化
- 使用 polygon mask 取代 pixel mask，加快整體處理速度。

---

## v2.0.0

### 新增
- 外觀相似度模型 (Appearance Similarity Model)。

### 版本說明
- 系統進入可應用階段。

---

## v1.0.0

### 版本說明
- 初階開發與測試階段。