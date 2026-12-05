"""Manifest-based Hub storage. No credentials are serialized into an artifact.

Each publish is one atomic Hub commit containing files and their manifest. Readers
pin that commit, validate every byte, and only then replace their local directory.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import shutil
import tempfile
import time
import re
from email.utils import parsedate_to_datetime
from pathlib import Path, PurePosixPath
from typing import Any

from huggingface_hub import HfApi, CommitOperationAdd, CommitOperationDelete, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError, HfHubHTTPError
from tqdm.auto import tqdm

from nl2sql.utils.logging import get_logger

logger = get_logger(__name__)
FORMAT = 1


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(*values: Any) -> str:
    return hashlib.sha256(json.dumps(values, sort_keys=True, default=str).encode()).hexdigest()[:24]


def code_versions(*relative_paths: str) -> dict:
    root = Path(__file__).resolve().parents[1]
    return {p: digest(root / p) for p in relative_paths}


def dependency_versions() -> dict:
    result = {}
    for name in ("torch", "transformers", "sqlglot", "datasets", "numpy", "pydantic"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = "missing"
    return result


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def inventory(folder: Path) -> dict:
    return {p.relative_to(folder).as_posix(): {"sha256": digest(p), "size": p.stat().st_size}
            for p in sorted(folder.rglob("*")) if p.is_file() and not p.is_symlink()
            and not any(x.startswith(".") for x in p.relative_to(folder).parts)
            and not p.name.endswith((".tmp", ".part", "-wal", "-shm"))}


class HubStore:
    def __init__(self, cfg, api=None, downloader=None):
        self.cfg = cfg
        self.api = api or HfApi(token=cfg.token or os.environ.get("HF_TOKEN"))
        self.download = downloader or hf_hub_download
        self.repo_id = cfg.repo_id
        self.repo_type = cfg.repo_type
        self._info = None
        self.commit_count = 0
        self._next_commit = 0.0
        self._state_path = (Path(cfg.sync_state_dir) / "quota.json"
                            if getattr(cfg, "sync_state_dir", None) else None)
        self._load_quota()

    def _load_quota(self):
        if self._state_path and self._state_path.exists():
            try:
                self._next_commit=float(json.loads(self._state_path.read_text()).get(self.repo_id,0))
            except (ValueError,TypeError,OSError):
                pass

    def _cooldown(self, until):
        self._next_commit = until
        if self._state_path:
            try:
                state=json.loads(self._state_path.read_text()) if self._state_path.exists() else {}
                if not isinstance(state,dict):state={}
            except (ValueError,OSError):state={}
            state[self.repo_id]=until
            atomic_json(self._state_path,state)

    def _commit(self, fn):
        delay = self._next_commit - time.time()
        if delay > 60:
            raise OSError(f"Hub commit quota cooling down for {delay:.0f}s; local artifacts retained")
        if delay > 0:
            time.sleep(delay)
        result = self.retry("Commit artifacts", fn)
        self.commit_count += 1
        self._cooldown(time.time() + getattr(self.cfg, "min_commit_interval_sec", 0))
        return result

    def retry(self, label, fn):
        for attempt in range(self.cfg.retries):
            try:
                return fn()
            except (EntryNotFoundError, RepositoryNotFoundError):
                raise
            except (OSError, HfHubHTTPError) as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if status is not None and status < 500 and status not in (408, 429):
                    raise
                if attempt + 1 == self.cfg.retries:
                    raise
                delay = min(30, 2 ** attempt)
                if status == 429:
                    headers = getattr(exc.response, "headers", {})
                    try:
                        retry = headers.get("Retry-After")
                        if retry:
                            try:
                                wait = float(retry)
                            except ValueError:
                                wait = parsedate_to_datetime(retry).timestamp() - time.time()
                        else:
                            reset = re.search(r"(?:^|[;,\s])t=(\d+)", headers.get("RateLimit", ""))
                            if not reset:
                                raise ValueError("No quota reset metadata")
                            wait = float(reset.group(1))
                        delay = max(delay, wait)
                    except (ValueError, TypeError):
                        self._cooldown(time.time() + 3600)
                        logger.warning("Hub rate limit reached; local artifacts retained. Retry after quota resets.")
                        raise
                    self._cooldown(time.time() + delay)
                    if delay > 60:
                        logger.warning("Hub rate limit reached (retry after %.0fs); local artifacts retained.", delay)
                        raise
                # Do not log response bodies, headers, or URLs containing credentials.
                logger.warning("%s failed (%s); retry %d/%d in %ds", label,
                               type(exc).__name__, attempt + 1, self.cfg.retries, delay)
                time.sleep(delay)

    def initialize(self):
        who = self.retry("Authentication", self.api.whoami)
        if not self.repo_id:
            self.repo_id = f"{who['name']}/nl2sql-state"
            self.cfg.repo_id = self.repo_id
        self._load_quota()
        try:
            self.refresh()
            logger.info("Found existing private storage: %s", self.repo_id)
        except RepositoryNotFoundError:
            self.retry("Create repository", lambda: self.api.create_repo(
                repo_id=self.repo_id, repo_type=self.repo_type, private=self.cfg.private, exist_ok=True))
            self.refresh()
        if self.cfg.private and not self._info.private:
            raise ValueError("Configured private storage points to a public repository; choose a private repo or explicitly set private=False.")
        # An actual write + read-back verifies scoped write permissions, including
        # tokens whose whoami succeeds but which cannot write the chosen repo.
        probe = b'{"format": 1, "storage": "nl2sql"}\n'
        self._commit(lambda: self.api.upload_file(
            repo_id=self.repo_id, repo_type=self.repo_type,
            path_in_repo="metadata/storage.json", path_or_fileobj=probe,
            commit_message="Verify NL2SQL persistent storage"))
        self.refresh()
        p = self._download("metadata/storage.json", self._info.sha)
        if p.read_bytes() != probe:
            raise IOError("Hub write/read verification failed")
        logger.info("Authenticated as %s; storage read/write verified; %d files, %.2f GB",
                    who["name"], len(self._info.siblings), self.remote_bytes / 1e9)
        return self

    def refresh(self):
        self._info = self.retry("Inspect repository", lambda: self.api.repo_info(
            self.repo_id, repo_type=self.repo_type, files_metadata=True))
        return self._info

    @property
    def remote_bytes(self):
        return sum(getattr(f, "size", 0) or 0 for f in self._info.siblings) if self._info else 0

    def _download(self, name, revision):
        return Path(self.retry(f"Download {name}", lambda: self.download(
            self.repo_id, name, repo_type=self.repo_type, revision=revision,
            token=self.cfg.token or os.environ.get("HF_TOKEN"))))

    @staticmethod
    def _parts(namespace, key):
        for value in (namespace, key):
            p = PurePosixPath(value)
            if not p.parts or p.is_absolute() or ".." in p.parts or "\\" in value:
                raise ValueError("Unsafe artifact path")
        return f"{namespace}/{key}", f"manifests/{namespace}/{key}.json"

    def manifest(self, namespace, key):
        prefix, name = self._parts(namespace, key)
        if self._info is None:
            self.refresh()
        if name not in {f.rfilename for f in self._info.siblings}:
            return None
        try:
            value = json.loads(self._download(name, self._info.sha).read_text())
            if not isinstance(value, dict) or value.get("format") != FORMAT or value.get("prefix") != prefix:
                return None
            files = value["files"]
            if not isinstance(files, dict) or not files:
                return None
            for rel, meta in files.items():
                path = PurePosixPath(rel)
                if (not path.parts or path.is_absolute() or ".." in path.parts
                        or "\\" in rel or path.as_posix() != rel
                        or any(part.startswith(".") for part in path.parts)):
                    raise ValueError("Unsafe path in remote manifest")
                if (not isinstance(meta, dict) or type(meta.get("size")) is not int
                        or meta["size"] < 0 or not isinstance(meta.get("sha256"), str)
                        or len(meta["sha256"]) != 64
                        or any(c not in "0123456789abcdef" for c in meta["sha256"])):
                    raise ValueError("Invalid checksum metadata")
            return value
        except (ValueError, TypeError, KeyError, EntryNotFoundError):
            logger.warning("Invalidated manifest %s", name)
            return None

    def restore(self, namespace, key, target: Path):
        if not self.cfg.cache_enabled:
            return False
        value = self.manifest(namespace, key)
        if value is None:
            logger.info("Cache miss: %s/%s", namespace, key)
            return False
        # Validate existing files, including local files left by an interruption.
        def valid(p, meta):
            return not p.is_symlink() and p.is_file() and p.stat().st_size == meta["size"] and digest(p) == meta["sha256"]
        target = Path(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".restore-", dir=target.parent) as tmp:
            staging = Path(tmp)
            try:
                for rel, meta in tqdm(value["files"].items(), desc=f"Restore {namespace}", unit="file"):
                    out = staging / rel
                    out.parent.mkdir(parents=True, exist_ok=True)
                    src = target / rel
                    if not valid(src, meta):
                        src = self._download(f"{value['prefix']}/{rel}", self._info.sha)
                    if not valid(src, meta):
                        raise ValueError(f"Checksum mismatch: {rel}")
                    shutil.copyfile(src, out)
                if target.exists():
                    shutil.rmtree(target)
                os.replace(staging, target)
            except (ValueError, EntryNotFoundError) as exc:
                logger.warning("Invalidated %s/%s (%s)", namespace, key, type(exc).__name__)
                return False
        logger.info("Cache hit: %s/%s (%d files)", namespace, key, len(value["files"]))
        return True

    def publish(self, namespace, key, folder: Path):
        return self.publish_many([(namespace, key, folder)])

    def publish_many(self, entries):
        """Commit a batch of independent artifacts atomically; retain v1 manifests."""
        self.refresh()
        operations = []
        manifests = []
        seen = set()
        for namespace, key, folder in entries:
            prefix, manifest_name = self._parts(namespace, key)
            if prefix in seen:
                raise ValueError("Duplicate artifact in upload batch")
            seen.add(prefix)
            folder = Path(folder)
            files = inventory(folder)
            if not files:
                continue
            old = self.manifest(namespace, key)
            if old and old["files"] == files:
                logger.info("Already synchronized: %s", prefix)
                continue
            for rel, meta in files.items():
                if old is None or old["files"].get(rel) != meta:
                    logger.info("Queue upload %s/%s (%.2f MB)", prefix, rel, meta["size"] / 1e6)
                    operations.append(CommitOperationAdd(path_in_repo=f"{prefix}/{rel}",
                                                        path_or_fileobj=str(folder / rel)))
            if old:
                operations.extend(CommitOperationDelete(path_in_repo=f"{prefix}/{rel}")
                                  for rel in old["files"] if rel not in files)
            manifest = {"format": FORMAT, "prefix": prefix, "files": files}
            operations.append(CommitOperationAdd(path_in_repo=manifest_name,
                              path_or_fileobj=json.dumps(manifest, sort_keys=True).encode()))
            manifests.append((namespace, key, manifest))
        if not operations:
            return None
        logger.info("Uploading %d artifacts in one Hub commit (%d operations)", len(manifests), len(operations))
        parent = self._info.sha
        try:
            commit = self._commit(lambda: self.api.create_commit(
                repo_id=self.repo_id, repo_type=self.repo_type, operations=operations,
                parent_commit=parent,
                commit_message=f"Sync {len(manifests)} NL2SQL artifacts"))
        except (OSError, HfHubHTTPError):
            # A connection can disappear AFTER the server accepted the commit.
            # Inspect the resulting manifests instead of overwriting a newer head.
            self.refresh()
            if not all(self.manifest(ns, key) == value for ns, key, value in manifests):
                raise
            commit = type("RecoveredCommit", (), {"commit_url":
                f"https://huggingface.co/{'datasets/' if self.repo_type == 'dataset' else ''}{self.repo_id}/commit/{self._info.sha}"})()
            self._cooldown(time.time() + getattr(self.cfg, "min_commit_interval_sec", 0))
        self.refresh()
        remote = {f.rfilename: f for f in self._info.siblings}
        for namespace, key, manifest in manifests:
            prefix, files = manifest["prefix"], manifest["files"]
            if self.manifest(namespace, key) != manifest:
                raise IOError(f"Upload manifest verification failed: {prefix}")
            for rel, meta in files.items():
                entry = remote.get(f"{prefix}/{rel}")
                if entry is None or entry.size != meta["size"]:
                    raise IOError(f"Upload size verification failed: {prefix}/{rel}")
                lfs = getattr(entry, "lfs", None)
                remote_sha = (lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None))
                if remote_sha:
                    if remote_sha != meta["sha256"]:
                        raise IOError(f"Upload checksum verification failed: {prefix}/{rel}")
                elif digest(self._download(f"{prefix}/{rel}", self._info.sha)) != meta["sha256"]:
                    raise IOError(f"Upload checksum verification failed: {prefix}/{rel}")
            logger.info("Synchronized and verified %s: %d files, %.2f MB", prefix,
                        len(files), sum(x["size"] for x in files.values()) / 1e6)
        return str(commit.commit_url)
