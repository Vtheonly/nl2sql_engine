"""Verified migration of unchanged data transforms from the former preparation file.

Removing obsolete training datasets and downstream record filtering does not change
serialized cache contents. Reuse the old key ONLY while these exact canonical
transformations match the reviewed implementation. Future transformation edits
fall back to a new fingerprint, preserving integrity instead of blind reuse.
"""
import ast
import hashlib
from pathlib import Path
from nl2sql.artifacts.store import code_versions

LEGACY_PREPARE_SHA256="9b15a92e5c7efddc39046d076080b712b62e07a06c228ebbce4e44029dde79b1"
REVIEWED_TRANSFORMS={"schema":"a6e53858207c6aa1e020b794730a4389c1bd73268c7fa108bfab27baba66f2fa","records":"edf45a58fa6f1e6643eb248e930bd7b35f353c5496eab34c986479456b433409"}

def cache_versions(scope,*paths):
    versions=code_versions(*paths)
    path=Path(__file__).with_name('prepare.py')
    source=path.read_text();tree=ast.parse(source)
    names={'build_db_caches'} if scope=='schema' else {'ExampleRecord','extract_gold_schema_targets','prepare_records'}
    signature=hashlib.sha256(''.join(ast.get_source_segment(source,n) for n in tree.body
        if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names).encode()).hexdigest()
    if signature==REVIEWED_TRANSFORMS[scope]:
        versions['datasets/prepare.py']=LEGACY_PREPARE_SHA256
    return versions
