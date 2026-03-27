"""
logger.py - 統一 logging 初始化
- 同時輸出到 console 和 log 檔案
- 檔案使用 RotatingFileHandler（單檔最大 10MB，保留 5 個備份）
- 其他模組直接 `import logging; logger = logging.getLogger(__name__)` 即可
"""

import logging
import logging.handlers
from pathlib import Path

from config import settings


def setup_logging():
    """
    應用程式啟動時呼叫一次。
    設定 root logger，子模組 logger 自動繼承。
    Guard：若已有 handler 則直接跳過，避免模組被多次 import 時重複加入。
    """
    root = logging.getLogger()

    # ── Guard：已初始化過就跳過 ───────────────────────────────
    if root.handlers:
        return

    log_dir: Path = settings.output.log_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / settings.output.log_file

    fmt = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )

    root.setLevel(logging.INFO)

    # ── Console handler ───────────────────────────────────────
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(fmt)
    root.addHandler(console_handler)

    # ── File handler（Rotating）──────────────────────────────
    file_handler = logging.handlers.RotatingFileHandler(
        filename=log_path,
        maxBytes=10 * 1024 * 1024,  # 10 MB
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setFormatter(fmt)
    root.addHandler(file_handler)

    logging.info(f"Logging 初始化完成，log 檔案: {log_path}")
    