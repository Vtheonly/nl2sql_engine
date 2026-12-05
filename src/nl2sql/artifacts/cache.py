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
    def __init__(self, root: Path, store=None, batch_size: int = 1,
                 max_batch_files: int = 256, max_batch_bytes: int = 512 * 1024 * 1024):
        self.root, self.store = Path(root), store
        self.batch_size = max(1, batch_size)
        self.pending = {}
        self.max_batch_files = max(1, max_batch_files)
        self.max_batch_bytes = max(1, max_batch_bytes)
        self.destination = {"repo_id": getattr(store, "repo_id", type(store).__qualname__),
                            "repo_type": getattr(store, "repo_type", None)}
        # Completion and synchronization are independent. Rediscover all completed
        # local work, including a crash after rename but before journal creation.
        if self.store and self.root.exists():
            for marker in self.root.rglob(".complete.json"):
                target = marker.parent
                try:
                    files = inventory(target)
                    if json.loads(marker.read_text()) != files:
                        continue
                    synced = target / ".synced.json"
                    if synced.is_file() and json.loads(synced.read_text()) == self._ack(files):
                        continue
                    relative = target.relative_to(self.root)
                    namespace, key = relative.parent.as_posix(), relative.name
                    self.pending[(namespace, key)] = target
                except (ValueError, OSError):
                    continue
        self._journal()

    def _ack(self, files):
        return {"destination": self.destination, "files": files}

    def _journal(self):
        if self.store:
            atomic_json(self.root / ".pending-uploads.json", [
                {"namespace": ns, "key": key} for ns, key in self.pending])

    def _queue(self, namespace, key, target):
        if not self.store:
            return
        synced = target / ".synced.json"
        try:
            if synced.is_file() and json.loads(synced.read_text()) == self._ack(inventory(target)):
                return
        except (OSError, ValueError):
            pass
        self.pending[(namespace, key)] = target
        self._journal()
        if len(self.pending) >= self.batch_size:
            self.flush()

    def flush(self):
        """Only clear pending uploads after verification. Local data survives failures."""
        if not self.pending:
            return
        while self.pending:
            entries, count, size = [], 0, 0
            for (ns, key), path in list(self.pending.items()):
                files = inventory(path)
                n, total = len(files) + 1, sum(v["size"] for v in files.values())
                if entries and (len(entries) >= self.batch_size or
                                count + n > self.max_batch_files or
                                size + total > self.max_batch_bytes):
                    break
                if n > self.max_batch_files or total > self.max_batch_bytes:
                    raise ValueError(f"Artifact exceeds upload batch bounds: {ns}/{key}")
                marker = path / ".complete.json"
                if not marker.is_file() or json.loads(marker.read_text()) != files:
                    raise ValueError(f"Pending artifact is incomplete: {ns}/{key}")
                entries.append((ns, key, path))
                count += n
                size += total
            # Keep the journal until the store has verified the server commit.
            if hasattr(self.store, "publish_many"):
                self.store.publish_many(entries)
            else:
                for entry in entries:
                    self.store.publish(*entry)
            for ns, key, path in entries:
                atomic_json(path / ".synced.json", self._ack(inventory(path)))
                del self.pending[(ns, key)]
            self._journal()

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
