import json
from types import SimpleNamespace

import httpx
import pytest
from nl2sql.artifacts.cache import ArtifactCache
from nl2sql.artifacts.store import HubStore, HfHubHTTPError
from nl2sql.config import HubConfig


class Store:
    def __init__(self):
        self.batches = []
    def restore(self, *args):
        return False
    def publish_many(self, entries):
        self.batches.append([(ns, key) for ns, key, _ in entries])


def test_restart_flush_without_revisiting_cache_keys(tmp_path):
    remote = Store()
    cache = ArtifactCache(tmp_path, remote, batch_size=16)
    cache.get('graphs/v2', 'one', lambda p: (p / 'data').write_text('ok'))
    assert json.loads((tmp_path / '.pending-uploads.json').read_text())
    restarted = ArtifactCache(tmp_path, remote, batch_size=16)
    restarted.flush()
    assert remote.batches == [[('graphs/v2', 'one')]]
    ArtifactCache(tmp_path, remote, batch_size=16).flush()
    assert len(remote.batches) == 1


def test_batch_byte_bounds_and_changed_local_files(tmp_path):
    remote = Store()
    cache = ArtifactCache(tmp_path, remote, batch_size=16, max_batch_bytes=5)
    for i in range(3):
        cache.get('test', str(i), lambda p: (p / 'data').write_text('123'))
    cache.flush()
    assert [len(b) for b in remote.batches] == [1, 1, 1]
    path = tmp_path / 'test/0/data'
    path.write_text('bad')
    # Corrupt completed artifacts are not rediscovered as pending valid work.
    assert not ArtifactCache(tmp_path, remote).pending


def test_quota_metadata_survives_restart(tmp_path, monkeypatch):
    from nl2sql.artifacts import store as module
    monkeypatch.setattr(module.time, 'sleep', lambda _: pytest.fail('No hour-long retry'))
    cfg = HubConfig(repo_id='test/private', sync_state_dir=tmp_path)
    store = HubStore(cfg, api=object())
    response = httpx.Response(429, headers={'RateLimit': '"api";r=0;t=3600'},
                              request=httpx.Request('POST', 'https://huggingface.co'))
    def fail():
        raise HfHubHTTPError('Rate limit', response=response)
    with pytest.raises(HfHubHTTPError):
        store._commit(fail)
    restarted = HubStore(cfg, api=object())
    with pytest.raises(OSError, match='cooling down'):
        restarted._commit(lambda: pytest.fail('Must honor previous quota'))
