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


def test_sync_ack_is_bound_to_destination(tmp_path):
    first=Store();first.repo_id='one/private'
    cache=ArtifactCache(tmp_path,first)
    cache.get('test','key',lambda p:(p/'data').write_text('ok'))
    second=Store();second.repo_id='two/private'
    cache=ArtifactCache(tmp_path,second)
    cache.flush()
    assert second.batches==[[('test','key')]]


def test_real_store_batched_roundtrip_and_lost_server_ack(tmp_path,monkeypatch):
    from pathlib import Path
    from nl2sql.artifacts import store as module
    monkeypatch.setattr(module.time,'sleep',lambda _:None)
    class FakeHub:
        def __init__(self):
            self.sha='initial';self.files={};self.commits=0;self.lose_ack=False
        def repo_info(self,*args,**kwargs):
            return SimpleNamespace(sha=self.sha,private=True,siblings=[
                SimpleNamespace(rfilename=name,size=len(data),lfs=None) for name,data in self.files.items()])
        def create_commit(self,operations,parent_commit,**kwargs):
            if parent_commit!=self.sha:
                response=httpx.Response(409,request=httpx.Request('POST','https://huggingface.co'))
                raise HfHubHTTPError('Parent conflict',response=response)
            files=dict(self.files)
            for operation in operations:
                data=operation.path_or_fileobj
                files[operation.path_in_repo]=data if isinstance(data,bytes) else Path(data).read_bytes()
            self.files=files;self.commits+=1;self.sha=f'commit-{self.commits}'
            if self.lose_ack:
                self.lose_ack=False
                raise OSError('Response lost after successful commit')
            return SimpleNamespace(commit_url='https://huggingface.co/test/'+self.sha)
        def download(self,repo,name,revision,**kwargs):
            assert revision==self.sha
            path=tmp_path/'downloads'/name
            path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(self.files[name])
            return str(path)
    api=FakeHub();cfg=HubConfig(repo_id='test/private',min_commit_interval_sec=0)
    store=HubStore(cfg,api,api.download)
    cache=ArtifactCache(tmp_path/'cache',store,batch_size=2)
    cache.get('v2','one',lambda p:(p/'data').write_text('one'))
    api.lose_ack=True
    cache.get('v2','two',lambda p:(p/'data').write_text('two'))
    assert api.commits==1
    assert not cache.pending
    assert store.restore('v2','two',tmp_path/'restored')
    assert (tmp_path/'restored/data').read_text()=='two'
    cache.get('v2','one',lambda _:pytest.fail('Must reuse completed cache'))
    cache.flush()
    assert api.commits==1


def test_auto_discovered_repo_honors_persisted_quota_before_write_probe(tmp_path):
    import time
    quota=tmp_path/'quota.json'
    quota.write_text(json.dumps({'owner/nl2sql-state':time.time()+3600}))
    class Api:
        def whoami(self):return {'name':'owner'}
        def repo_info(self,*a,**k):return SimpleNamespace(private=True,sha='old',siblings=[])
        def upload_file(self,**kwargs):pytest.fail('Known exhausted quota must prevent another write probe')
    store=HubStore(HubConfig(repo_id=None,sync_state_dir=tmp_path),api=Api())
    with pytest.raises(OSError,match='cooling down'):
        store.initialize()
