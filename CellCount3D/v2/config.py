"""
config.py - 統一設定管理
- 敏感資訊從 .env 讀取
- 非敏感參數從 config.yaml 讀取
- 對外提供單一 `settings` 物件
"""

import os
from pathlib import Path
from dotenv import load_dotenv
import yaml

# 載入 .env（找不到檔案時靜默跳過，允許純環境變數部署）
load_dotenv()

# ── 讀取 config.yaml ──────────────────────────────────────────
_CONFIG_PATH = Path(__file__).parent / "config.yaml"

def _load_yaml() -> dict:
    with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

_yaml = _load_yaml()


# ── 設定物件 ──────────────────────────────────────────────────
class _DatabaseSettings:
    server:   str = os.getenv("DB_SERVER", "")
    port:     int = int(os.getenv("DB_PORT", 1433))
    name:     str = os.getenv("DB_NAME", "")
    user:     str = os.getenv("DB_USER", "")
    password: str = os.getenv("DB_PASSWORD", "")

    def validate(self):
        missing = [k for k, v in {
            "DB_SERVER": self.server,
            "DB_NAME":   self.name,
            "DB_USER":   self.user,
            "DB_PASSWORD": self.password,
        }.items() if not v]
        if missing:
            raise EnvironmentError(f"缺少必要的環境變數: {missing}")


class _StorageSettings:
    ip:           str = os.getenv("STORAGE_IP", "")
    image_root:   str = _yaml["storage"]["image_root"]
    aoi_suffix:   str = _yaml["storage"]["aoi_suffix"]
    focus_subdir: str = _yaml["storage"]["focus_subdir"]
    mount_point:  str = _yaml["storage"]["smb_mount_point"]

    @property
    def unc_base(self) -> str:
        """組建 SMB 基底路徑（Linux mount point）"""
        return self.mount_point


class _ModelSettings:
    rfdetr_path:             str = _yaml["model"]["rfdetr_path"]
    efficientnet_path:       str = _yaml["model"]["efficientnet_path"]
    efficientnet_embed_dim:  int = _yaml["model"]["efficientnet_embedding_dim"]


class _TrackerSettings:
    conf_threshold:        float = _yaml["tracker"]["conf_threshold"]
    crop_region:           str   = _yaml["tracker"]["crop_region"]
    tile_size:             int   = _yaml["tracker"]["tile_size"]
    overlap:               int   = _yaml["tracker"]["overlap"]
    merge_method:          str   = _yaml["tracker"]["merge_method"]
    merge_iou_threshold:   float = _yaml["tracker"]["merge_iou_threshold"]
    merge_dist_threshold:  float = _yaml["tracker"]["merge_dist_threshold"]
    match_score_threshold: float = _yaml["tracker"]["match_score_threshold"]
    min_distance_score:    float = _yaml["tracker"]["min_distance_score"]
    min_appearance_score:  float = _yaml["tracker"]["min_appearance_score"]
    max_missing_frames:    int   = _yaml["tracker"]["max_missing_frames"]
    search_radius:         float = _yaml["tracker"]["search_radius"]
    stationary_threshold:  float = _yaml["tracker"]["stationary_threshold"]
    skip_split:            bool  = _yaml["tracker"]["skip_split"]
    split_min_track_frames:   int   = _yaml["tracker"]["split_min_track_frames"]
    split_min_segment_frames: int   = _yaml["tracker"]["split_min_segment_frames"]
    split_peak_prominence:    float = _yaml["tracker"]["split_peak_prominence"]
    split_cs_confirm:         int   = _yaml["tracker"]["split_cs_confirm"]
    skip_2d_viz:              bool  = _yaml["tracker"]["skip_2d_viz"]

    @property
    def crop_region_tuple(self) -> tuple:
        return tuple(map(int, self.crop_region.split(",")))


class _OutputSettings:
    base_dir:   Path = Path(_yaml["output"]["base_dir"])
    log_dir:    Path = Path(_yaml["output"]["log_dir"])
    log_file:   str  = _yaml["output"]["log_file"]
    records_db: Path = Path(_yaml["output"]["records_db"])


class _ApiSettings:
    host:                 str = _yaml["api"]["host"]
    port:                 int = _yaml["api"]["port"]
    max_concurrent_tasks: int = _yaml["api"]["max_concurrent_tasks"]
    version:              str = _yaml["api"]["version"]
    forward_url:          str = _yaml["api"]["forward_url"]



class _CountingSettings:
    small_roi:       str   = _yaml["counting"]["small_roi"]
    min_track_frames: int  = _yaml["counting"]["min_track_frames"]
    split_threshold: float = _yaml["counting"]["split_threshold"]
    focus_metric:    str   = _yaml["counting"]["focus_metric"]
    cell_multiplier: float = _yaml["counting"]["cell_multiplier"]

    @property
    def small_roi_tuple(self) -> tuple:
        return tuple(map(int, self.small_roi.split(",")))


class Settings:
    db      = _DatabaseSettings()
    storage = _StorageSettings()
    model   = _ModelSettings()
    tracker = _TrackerSettings()
    counting = _CountingSettings()
    output  = _OutputSettings()
    api     = _ApiSettings()

    def validate(self):
        """啟動時呼叫，確保必要設定都存在"""
        self.db.validate()
        # 確保輸出資料夾存在
        self.output.base_dir.mkdir(parents=True, exist_ok=True)
        self.output.log_dir.mkdir(parents=True, exist_ok=True)


# 單一 settings 實例，其他模組 `from config import settings` 即可
settings = Settings()
