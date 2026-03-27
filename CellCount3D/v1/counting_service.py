import json
import logging
from math import ceil
from pathlib import Path
from config import settings

logger = logging.getLogger(__name__)

class CountingService:
    def __init__(self):
        self.multiplier = settings.counting.cell_multiplier

    def _find_best_focus_frame(self, frames, focus_metric):
        metric_key = f"focus_{focus_metric}"
        # Filter frames that have a real detection (not a missing frame)
        det_frames = [f for f in frames if f.get("center") is not None]
        if not det_frames:
            return None
        # Try to find by metric, fallback to first frame
        try:
            return max(det_frames, key=lambda f: f.get(metric_key, 0))
        except:
            return det_frames[0]

    def _count_splits(self, bbox_width, bbox_height, split_threshold):
        max_edge = max(bbox_width, bbox_height)
        if max_edge <= split_threshold:
            return 1
        return ceil(bbox_width / split_threshold) * ceil(bbox_height / split_threshold)

    def calculate_count_from_trajectory(self, trajectory_json_path: Path) -> dict:
        cfg = settings.counting
        # We need to make sure small_roi and other params are accessible
        # For v1, we can just use settings directly
        small_roi = settings.counting.small_roi_tuple
        min_frames = settings.counting.min_track_frames
        split_threshold = settings.counting.split_threshold
        focus_metric = settings.counting.focus_metric
        multiplier = self.multiplier

        with open(trajectory_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        raw_tracks = data.get("tracks", [])
        
        # 1. Filter by min_frames
        tracks = [t for t in raw_tracks if len(t["frames"]) >= min_frames]
        
        # 2. Filter by ROI (Resident tracks)
        def is_resident(track_frames):
            det_frames = [f for f in track_frames if f.get("center") is not None]
            if not det_frames: return False
            cx, cy = det_frames[-1]["center"]
            rx, ry, rw, rh = small_roi
            return rx <= cx <= rx + rw and ry <= cy <= ry + rh

        resident = [t for t in tracks if is_resident(t["frames"])]

        # 3. Viability Statistics
        # In cell_tracker_full.py, we save 'is_live' to the track dictionary
        live_tracks = [t for t in resident if t.get("is_live", False)]
        num_live = len(live_tracks)
        num_total = len(resident)
        viability = (num_live / num_total * 100) if num_total > 0 else 0.0

        # 4. Counting
        min_tracks = len(resident)
        max_tracks = 0
        for track in resident:
            best_frame = self._find_best_focus_frame(track["frames"], focus_metric)
            if best_frame is None:
                max_tracks += 1
                continue
            bbox = best_frame.get("bbox", [0, 0, 0, 0])
            if len(bbox) < 4:
                max_tracks += 1
                continue
            num_spheres = self._count_splits(float(bbox[2]), float(bbox[3]), split_threshold)
            max_tracks += num_spheres

        return {
            "min_tracks": min_tracks,
            "max_tracks": max_tracks,
            "min_cells":  min_tracks * multiplier,
            "max_cells":  max_tracks * multiplier,
            "num_live":   num_live,
            "viability":  viability
        }

    def format_counting_result(self, folder_results: list[dict]) -> str:
        parts = []
        for r in sorted(folder_results, key=lambda x: x.get("folder_id", "")):
            fid = r.get("folder_id", "000")
            min_str = f"{r['min_cells']/1e6:.2f} x 1e6"
            max_str = f"{r['max_cells']/1e6:.2f} x 1e6"
            viability = r.get("viability", 0.0)
            parts.append(f"{fid}: {min_str} ~ {max_str}, Viability: {viability:.1f}%")
        return ", ".join(parts)
