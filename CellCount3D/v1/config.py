import os
from pathlib import Path
from dotenv import load_dotenv
import yaml

load_dotenv()

# ── 讀取 config.yaml ──────────────────────────────────────────
_BASE_DIR = Path(__file__).parent
_CONFIG_PATH = _BASE_DIR / "config.yaml"

def _load_yaml() -> dict:
    if not _CONFIG_PATH.exists():
        return {}
    with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

_yaml = _load_yaml()

class _DatabaseSettings:
    server:   str = os.getenv("DB_SERVER", "")
    port:     int = int(os.getenv("DB_PORT", 1433))
    name:     str = os.getenv("DB_NAME", "")
    user:     str = os.getenv("DB_USER", "")
    password: str = os.getenv("DB_PASSWORD", "")

    def validate(self):
        # API excluded, but still keeping modularity
        pass

class _StorageSettings:
    image_root:   str = _yaml.get("storage", {}).get("image_root", "MCAOIPic")
    aoi_suffix:   str = _yaml.get("storage", {}).get("aoi_suffix", "_DispensingAOI")
    focus_subdir: str = _yaml.get("storage", {}).get("focus_subdir", "Focus")
    mount_point:  str = _yaml.get("storage", {}).get("smb_mount_point", "")

class _ModelSettings:
    def __init__(self, base_dir: Path):
        self.rfdetr_path:       str = str(base_dir / _yaml.get("model", {}).get("rfdetr_path", "segmentation_model.pth"))
        self.efficientnet_path: str = str(base_dir / _yaml.get("model", {}).get("efficientnet_path", "embedding_model_256.pth"))
        self.efficientnet_embed_dim: int = _yaml.get("model", {}).get("efficientnet_embedding_dim", 256)

class _TrackerSettings:
    conf_threshold:        float = _yaml.get("tracker", {}).get("conf_threshold", 0.2)
    crop_region:           str   = _yaml.get("tracker", {}).get("crop_region", "160,164,2260,1720")
    tile_size:             int   = _yaml.get("tracker", {}).get("tile_size", 640)
    overlap:               int   = _yaml.get("tracker", {}).get("overlap", 100)
    merge_method:          str   = _yaml.get("tracker", {}).get("merge_method", "overlap")
    merge_iou_threshold:   float = _yaml.get("tracker", {}).get("merge_iou_threshold", 0.5)
    merge_dist_threshold:  float = _yaml.get("tracker", {}).get("merge_dist_threshold", 30.0)
    match_score_threshold: float = _yaml.get("tracker", {}).get("match_score_threshold", 62.0)
    min_distance_score:    float = _yaml.get("tracker", {}).get("min_distance_score", 45.0)
    min_appearance_score:  float = _yaml.get("tracker", {}).get("min_appearance_score", 50.0)
    max_missing_frames:    int   = _yaml.get("tracker", {}).get("max_missing_frames", 3)
    search_radius:         float = _yaml.get("tracker", {}).get("search_radius", 80.0)
    stationary_threshold:  float = _yaml.get("tracker", {}).get("stationary_threshold", 4.0)
    skip_split:            bool  = _yaml.get("tracker", {}).get("skip_split", False)
    split_min_track_frames:   int   = _yaml.get("tracker", {}).get("split_min_track_frames", 10)
    split_min_segment_frames: int   = _yaml.get("tracker", {}).get("split_min_segment_frames", 8)
    split_peak_prominence:    float = _yaml.get("tracker", {}).get("split_peak_prominence", 0.15)
    split_cs_confirm:         int   = _yaml.get("tracker", {}).get("split_cs_confirm", 2)
    skip_2d_viz:              bool  = _yaml.get("tracker", {}).get("skip_2d_viz", False)

    @property
    def crop_region_tuple(self) -> tuple:
        return tuple(map(int, self.crop_region.split(",")))

class _OutputSettings:
    def __init__(self, base_dir: Path):
        self.base_dir:   Path = base_dir / _yaml.get("output", {}).get("base_dir", "./outputs")
        self.log_dir:    Path = base_dir / _yaml.get("output", {}).get("log_dir", "./logs")
        self.log_file:   str  = _yaml.get("output", {}).get("log_file", "app.log")
        self.records_db: Path = base_dir / _yaml.get("output", {}).get("records_db", "./records.db")

class _CountingSettings:
    small_roi:       str   = _yaml.get("counting", {}).get("small_roi", "240,244,2100,1560")
    min_track_frames: int  = _yaml.get("counting", {}).get("min_track_frames", 3)
    split_threshold: float = _yaml.get("counting", {}).get("split_threshold", 25.0)
    focus_metric:    str   = _yaml.get("counting", {}).get("focus_metric", "laplacian")
    cell_multiplier: float = _yaml.get("counting", {}).get("cell_multiplier", 3772.25)
    viability_threshold: float = _yaml.get("counting", {}).get("viability_threshold", 15.0)

    @property
    def small_roi_tuple(self) -> tuple:
        return tuple(map(int, self.small_roi.split(",")))

class Settings:
    def __init__(self, base_dir: Path):
        self.db       = _DatabaseSettings()
        self.storage  = _StorageSettings()
        self.model    = _ModelSettings(base_dir)
        self.tracker  = _TrackerSettings()
        self.counting = _CountingSettings()
        self.output   = _OutputSettings(base_dir)

    def validate(self):
        self.output.base_dir.mkdir(parents=True, exist_ok=True)
        self.output.log_dir.mkdir(parents=True, exist_ok=True)

settings = Settings(_BASE_DIR)
