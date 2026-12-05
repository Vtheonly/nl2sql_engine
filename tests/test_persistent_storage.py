"""Offline fault injection for manifest integrity and transactional cache builds."""
from pathlib import Path
from types import SimpleNamespace
import json

import pytest

from nl2sql.artifacts.cache import ArtifactCache
from nl2sql.artifacts.store import HubStore, digest
from nl2sql.config import HubConfig


def test_interrupted_build_and_stale_files(tmp_path):
    cache = ArtifactCache(tmp_path)
    target = tmp_path / "test" / "key"
    target.mkdir(parents=True)
    (target / "stale").write_text("old")

    def fail(folder):
        (folder / "partial").write_text("incomplete")
        raise OSError("interrupted")

    with pytest.raises(OSError):
        cache.get("test", "key", fail)
    assert not (target / ".complete.json").exists()
    assert not (target / "partial").exists()
    result = cache.get("test", "key", lambda p: (p / "good").write_text("ok"))
    assert (result / "good").read_text() == "ok"
    assert not (result / "stale").exists()
    assert cache.get("test", "key", fail) == result


def test_failed_upload_preserves_local_completed_artifact(tmp_path):
    class FakeStore:
        attempts = 0

        def restore(self, *args):
            return False

        def publish(self, *args):
            self.attempts += 1
            if self.attempts == 1:
                raise OSError("network")

    store = FakeStore()
    cache = ArtifactCache(tmp_path, store)
    build = lambda p: (p / "data").write_text("ok")
    with pytest.raises(OSError):
        cache.get("test", "key", build)
    assert (tmp_path / "test/key/.complete.json").exists()
    def must_not_rebuild(folder):
        pytest.fail("Completed local data must be reused")
    # A new cache instance also rediscovers the completed local artifact.
    cache = ArtifactCache(tmp_path, store)
    assert cache.get("test", "key", must_not_rebuild).is_dir()
    assert store.attempts == 2


def make_store(tmp_path, payload):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(payload))
    store = HubStore(HubConfig(repo_id="test/private"), api=object(),
                     downloader=lambda *a, **k: manifest)
    store._info = SimpleNamespace(sha="rev", siblings=[
        SimpleNamespace(rfilename="manifests/test/key.json")])
    return store


@pytest.mark.parametrize("files", [[], {"../escape": {}}, {"data": {"size": -1}},
                                 {"data": {"size": 1, "sha256": "bad"}}])
def test_invalid_manifest_is_cache_miss(tmp_path, files):
    store = make_store(tmp_path, {"format": 1, "prefix": "test/key", "files": files})
    assert store.manifest("test", "key") is None
    assert not store.restore("test", "key", tmp_path / "target")


def test_checksum_failure_preserves_existing_target(tmp_path):
    source = tmp_path / "source"
    source.write_text("valid")
    store = make_store(tmp_path, {"format": 1, "prefix": "test/key",
        "files": {"data": {"size": 5, "sha256": digest(source)}}})
    target = tmp_path / "target"
    target.mkdir()
    (target / "old").write_text("keep")
    # Downloader returns manifest bytes instead of requested artifact.
    assert not store.restore("test", "key", target)
    assert (target / "old").read_text() == "keep"


def test_token_not_serialized():
    cfg = HubConfig(token="example-secret")
    assert "example-secret" not in cfg.model_dump_json()
    assert "example-secret" not in repr(cfg)


def test_batch_encoding_cache_safe_roundtrip(tmp_path):
    import torch
    from transformers import BatchEncoding
    from nl2sql.datasets.tokenized import plain_inputs, MergeInputs

    first = {"q": BatchEncoding({"input_ids": torch.tensor([[1, 2]]),
                                 "attention_mask": torch.tensor([[1, 1]])})}
    second = {"q": BatchEncoding({"input_ids": torch.tensor([[3]]),
                                  "attention_mask": torch.tensor([[1]])})}
    path = tmp_path / "inputs.pt"
    torch.save([plain_inputs(first), plain_inputs(second)], path)
    items = torch.load(path, weights_only=True)
    assert MergeInputs(0)(items)["q"]["input_ids"].tolist() == [[1, 2], [3, 0]]
    assert MergeInputs(0, "left")(items)["q"]["attention_mask"].tolist() == [[1, 1], [0, 1]]


def test_transient_upload_retry(monkeypatch):
    from nl2sql.artifacts import store as module
    calls = []
    monkeypatch.setattr(module.time, "sleep", lambda seconds: None)
    store = HubStore(HubConfig(retries=3), api=object())

    def operation():
        calls.append(1)
        if len(calls) < 3:
            raise OSError("connection interrupted")
        return "ok"

    assert store.retry("test upload", operation) == "ok"
    assert len(calls) == 3


def test_cache_batches_and_flushes_tail(tmp_path):
    class Store:
        def __init__(self):
            self.batches = []
        def restore(self, *args):
            return False
        def publish_many(self, entries):
            self.batches.append([(ns, key) for ns, key, _ in entries])
    store = Store()
    cache = ArtifactCache(tmp_path, store, batch_size=3)
    for i in range(5):
        cache.get("test", str(i), lambda p: (p / "data").write_text("ok"))
    assert [len(b) for b in store.batches] == [3]
    cache.flush()
    assert [len(b) for b in store.batches] == [3, 2]
    cache.flush()
    assert len(store.batches) == 2


def test_rate_limit_does_not_short_retry_hourly_quota(monkeypatch):
    from nl2sql.artifacts import store as module
    import httpx
    response = httpx.Response(429, headers={"Retry-After": "3600"},
                              request=httpx.Request("POST", "https://huggingface.co"))
    error = module.HfHubHTTPError("Rate limit", response=response)
    monkeypatch.setattr(module.time, "sleep", lambda _: pytest.fail("Must not spin on hourly quota"))
    store = HubStore(HubConfig(retries=4), api=object())
    def fail():
        raise error
    with pytest.raises(module.HfHubHTTPError):
        store.retry("test", fail)
