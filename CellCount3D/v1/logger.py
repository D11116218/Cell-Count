import logging
import logging.handlers
from pathlib import Path
from config import settings

def setup_logging():
    root = logging.getLogger()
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

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(fmt)
    root.addHandler(console_handler)

    file_handler = logging.handlers.RotatingFileHandler(
        filename=log_path,
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setFormatter(fmt)
    root.addHandler(file_handler)

    logging.info(f"Logging 初始化完成，log 檔案: {log_path}")
