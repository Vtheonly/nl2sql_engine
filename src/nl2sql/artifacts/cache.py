"""Component-scoped, checksum-validated local and remote cache."""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from nl2sql.artifacts.store import atomic_json, fingerprint, inventory
from nl2sql.utils.logging import get_logger

logger = get_logger(__name__)


class ArtifactCache:
    def __init__(self, root: Path, store=None, batch_size: int = 1):
        self.root, self.store = Path(root), store
        self.batch_size = max(1, batch_size)
        self.pending = {}

    def _queue(self, namespace, key, target):
        if not self.store:
            return
        self.pending[(namespace, key)] = target
        if len(self.pending) >= self.batch_size:
            self.flush()

    def flush(self):
        """Only clear pending uploads after verification. Local data survives failures."""
        if not self.pending:
            return
        entries = [(ns, key, path) for (ns, key), path in self.pending.items()]
        if hasattr(self.store, "publish_many"):
            self.store.publish_many(entries)
        else:
            for entry in entries:
                self.store.publish(*entry)
        self.pending.clear()

    def get(self, namespace, key, build):
        target = self.root / namespace / key
        marker = target / ".complete.json"
        try:
            valid = marker.is_file() and json.loads(marker.read_text()) == inventory(target)
        except (ValueError, OSError):
            valid = False
        if valid:
            logger.info("Local cache hit: %s/%s", namespace, key)
            self._queue(namespace, key, target)
            return target
        if self.store and self.store.restore(namespace, key, target):
            atomic_json(marker, inventory(target))
            return target
        target.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Building %s/%s", namespace, key)
        with tempfile.TemporaryDirectory(prefix=".build-", dir=target.parent) as tmp:
            staging = Path(tmp)
            build(staging)
            if not inventory(staging):
                raise ValueError(f"Empty artifact: {namespace}/{key}")
            atomic_json(staging / ".complete.json", inventory(staging))
            if target.exists():
                shutil.rmtree(target)
            staging.rename(target)
        self._queue(namespace, key, target)
        return target


def record_key(records):
    return fingerprint([r.model_dump(mode="json", exclude={"db_path"}) for r in records])
