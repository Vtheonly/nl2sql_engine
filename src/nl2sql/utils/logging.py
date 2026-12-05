from __future__ import annotations

import logging
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any

import psutil
import torch


def get_logger(name: str = "nl2sql", level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        fmt = logging.Formatter("[%(asctime)s] [%(levelname)s] %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S")
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


def get_resource_stats() -> dict[str, Any]:
    proc = psutil.Process()
    stats: dict[str, Any] = {
        "ram_rss_mb": round(proc.memory_info().rss / (1024 * 1024), 1),
        "cpu_percent": psutil.cpu_percent(interval=None),
        "ram_available_mb": round(psutil.virtual_memory().available / 2**20, 1),
        "ram_percent": psutil.virtual_memory().percent,
        "disk_free_gb": round(shutil.disk_usage(Path.cwd()).free / 1e9, 2),
    }
    if torch.cuda.is_available():
        stats["gpu_name"] = torch.cuda.get_device_name(0)
        stats["vram_allocated_mb"] = round(torch.cuda.memory_allocated(0) / (1024 * 1024), 1)
        stats["vram_peak_mb"] = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
        free, total = torch.cuda.mem_get_info()
        stats["vram_free_mb"] = round(free / 2**20, 1)
        stats["vram_total_mb"] = round(total / 2**20, 1)
        try:
            stats["gpu_utilization_percent"] = torch.cuda.utilization()
        except (RuntimeError, AttributeError, ImportError):
            pass
    return stats


class ResourceMonitor:
    """Periodic heartbeat also makes blocking extraction/indexing visibly alive."""
    def __init__(self, interval=30, path=None):
        self.interval, self.path = interval, Path(path) if path else None
        self.stop_event = threading.Event()

    def _run(self):
        import json
        while not self.stop_event.is_set():
            stats = {"time": time.time(), **get_resource_stats()}
            get_logger("nl2sql.resources").info("Hardware: %s", stats)
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a") as f:
                    f.write(json.dumps(stats) + "\n")
            self.stop_event.wait(self.interval)

    def __enter__(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop_event.set()
        self.thread.join(timeout=2)

