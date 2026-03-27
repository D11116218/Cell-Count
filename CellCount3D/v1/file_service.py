import logging
from pathlib import Path
from config import settings

logger = logging.getLogger(__name__)

def resolve_focus_dirs(db_rows: list[dict], job_ticket_no: str) -> list[dict]:
    if not db_rows or not job_ticket_no:
        return []

    results = []
    mount = Path(settings.storage.mount_point)
    aoi_suffix = settings.storage.aoi_suffix
    focus_subdir = settings.storage.focus_subdir

    rfid27_map: dict[str, list[dict]] = {}
    for row in db_rows:
        rfid_27 = row.get("RFID_27", "")
        rfid_41 = row.get("RFID", "")
        if not rfid_27 or not rfid_41:
            continue
        rfid27_map.setdefault(rfid_27, []).append(row)

    for rfid_27, rows in rfid27_map.items():
        aoi_dir = mount / rfid_27 / f"{job_ticket_no}{aoi_suffix}"
        if not aoi_dir.exists():
            continue

        existing_subdirs = {d.name: d for d in aoi_dir.iterdir() if d.is_dir()}
        for row in rows:
            rfid_41 = row["RFID"]
            if rfid_41 not in existing_subdirs:
                continue

            focus_dir = existing_subdirs[rfid_41] / focus_subdir
            if not focus_dir.exists():
                continue

            image_files = _scan_images(focus_dir)
            if not image_files:
                continue

            results.append({
                "RFID":          rfid_41,
                "RFID_27":       rfid_27,
                "job_ticket_no": job_ticket_no,
                "focus_dir":     focus_dir,
                "image_files":   image_files,
                "image_count":   len(image_files),
            })
    return results

def _parse_sort_key(path: Path) -> tuple:
    stem = path.stem
    parts = stem.split("_")
    try:
        time_key = parts[2] + parts[3]
        seq      = int(parts[5])
        return (time_key, seq)
    except (IndexError, ValueError):
        return ("", 0)

def _scan_images(directory: Path) -> list[Path]:
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
    all_files = [f for f in directory.iterdir() if f.is_file() and f.suffix.lower() in extensions]
    if not all_files:
        return []
    all_files.sort(key=_parse_sort_key)
    valid_files = [all_files[0]]
    prev_seq = _parse_sort_key(all_files[0])[1]
    for f in all_files[1:]:
        _, curr_seq = _parse_sort_key(f)
        if curr_seq > prev_seq:
            valid_files.append(f)
            prev_seq = curr_seq
        else:
            break
    return valid_files
