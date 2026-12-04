"""Component-scoped, checksum-validated local and remote cache."""
from __future__ import annotations

import json
from pathlib import Path

from nl2sql.artifacts.store import atomic_json, fingerprint, inventory
from nl2sql.utils.logging import get_logger

logger = get_logger(__name__)


class ArtifactCache:
    def __init__(self, root: Path, store=None):
        self.root, self.store = Path(root), store

    def get(self, namespace, key, build):
        target = self.root / namespace / key
        marker = target / ".complete.json"
        try:
            valid = marker.is_file() and json.loads(marker.read_text()) == inventory(target)
        except (ValueError, OSError):
            valid = False
        if valid:
            logger.info("Local cache hit: %s/%s", namespace, key)
            return target
        if self.store and self.store.restore(namespace, key, target):
            atomic_json(marker, inventory(target))
            return target
        target.mkdir(parents=True, exist_ok=True)
        logger.info("Building %s/%s", namespace, key)
        build(target)
        atomic_json(marker, inventory(target))
        if self.store:
            self.store.publish(namespace, key, target)
        return target


def record_key(records):
    return fingerprint([r.model_dump(mode="json", exclude={"db_path"}) for r in records])
