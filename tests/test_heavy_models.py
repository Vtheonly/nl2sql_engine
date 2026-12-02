"""Linker and verifier edge cases and retrieval regressions."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from nl2sql.db.introspect import ColumnInfo, JoinEdge, SchemaBundle, TableInfo
from nl2sql.db.value_index import ValueMatch
from nl2sql.models.schema_linker import ModernBertSchemaLinker
from nl2sql.models.verifier import ModernBertVerifier
from nl2sql.retrieval.schema_retriever import DenseTableEncoder, HybridSchemaRetriever


class TestSchemaLinker:
    def test_prune_with_empty_candidates(self, tiny_modernbert_dir: Path, shop_bundle) -> None:
        linker = ModernBertSchemaLinker(tiny_modernbert_dir).eval()
        assert linker.prune_schema("q", shop_bundle, [], []) == []

    def test_value_match_boost_selects_table(self, tiny_modernbert_dir: Path, shop_bundle, monkeypatch) -> None:
        """Tables carrying a grounded value match must survive pruning even when the
        linker head scores everything at zero (boost floor 0.75 > threshold 0.30)."""
        linker = ModernBertSchemaLinker(tiny_modernbert_dir).eval()
        monkeypatch.setattr(
            ModernBertSchemaLinker, "forward",
            lambda self, input_ids, attention_mask, table_labels=None, column_labels=None: {
                "loss": torch.tensor(0.0),
                "table_logits": [torch.zeros(0)],
                "column_logits": [torch.zeros(0)],
            },
        )
        vm = [ValueMatch(table_name="tickets", column_name="status", value="open", matched_phrase="open", score=1.0)]
        selected = linker.prune_schema(
            "open tickets", shop_bundle, shop_bundle.tables, vm,
            threshold=0.30, min_tables=1, max_tables=8, max_length=256,
        )
        names = {t.name for t in selected}
        assert "tickets" in names

    def test_min_tables_fallback(self, tiny_modernbert_dir: Path, shop_bundle, monkeypatch) -> None:
        linker = ModernBertSchemaLinker(tiny_modernbert_dir).eval()
        monkeypatch.setattr(
            ModernBertSchemaLinker, "forward",
            lambda self, input_ids, attention_mask, table_labels=None, column_labels=None: {
                "loss": torch.tensor(0.0),
                "table_logits": [torch.zeros(len(shop_bundle.tables))],
                "column_logits": [torch.zeros(0)],
            },
        )
        selected = linker.prune_schema(
            "q", shop_bundle, shop_bundle.tables, [],
            threshold=0.30, min_tables=2, max_tables=8, max_length=256,
        )
        # all-zero scores still keep the min-tables floor (FK bridging may add one more)
        assert 2 <= len(selected) <= 3

    def test_save_load_roundtrip_preserves_weights(self, tiny_modernbert_dir: Path, tmp_path: Path, shop_db) -> None:
        linker = ModernBertSchemaLinker(tiny_modernbert_dir)
        with torch.no_grad():
            linker.table_head[1].weight.add_(0.5)
        out_dir = tmp_path / "linker"
        linker.save_pretrained(out_dir)
        loaded = ModernBertSchemaLinker.from_pretrained_dir(out_dir)
        assert torch.allclose(loaded.table_head[1].weight, linker.table_head[1].weight)


class TestVerifier:
    def test_empty_candidates_returns_empty(self, tiny_modernbert_dir: Path) -> None:
        verifier = ModernBertVerifier(tiny_modernbert_dir).eval()
        assert verifier.score_candidates("q", "schema", []) == []

    def test_zero_temperature_is_clamped(self, tiny_modernbert_dir: Path, monkeypatch) -> None:
        verifier = ModernBertVerifier(tiny_modernbert_dir).eval()
        with torch.no_grad():
            verifier.temperature.fill_(0.0)
        monkeypatch.setattr(
            ModernBertVerifier, "forward",
            lambda self, input_ids, attention_mask, labels=None: {"logits": torch.zeros(input_ids.shape[0])},
        )
        scores = verifier.score_candidates("q", "schema", [("SELECT 1", "ok rows=1"), ("SELECT 2", "ok rows=2")])
        assert len(scores) == 2 and all(s == 0.5 for s in scores)  # sigmoid(0/0.05)

    def test_scores_are_bounded_probabilities(self, tiny_modernbert_dir: Path, shop_bundle) -> None:
        verifier = ModernBertVerifier(tiny_modernbert_dir).eval()
        scores = verifier.score_candidates(
            "how many open tickets", "Schema: [TBL] tickets", [("SELECT 1", "ok rows=1")]
        )
        assert len(scores) == 1 and 0.0 <= scores[0] <= 1.0


class TestDenseEncoderAndRetriever:
    def test_empty_encode_matches_model_dimension(self, tiny_modernbert_dir: Path) -> None:
        enc = DenseTableEncoder(str(tiny_modernbert_dir), device="cpu")
        empty = enc.encode([])
        one = enc.encode(["hello world"])
        assert empty.shape == (0, one.shape[1])
        assert float(np.linalg.norm(one[0]) - 1.0) < 1e-4  # L2-normalized

    def test_retriever_respects_small_table_budget(self) -> None:
        """max_candidate_tables=3 previously produced 5 tables via a negative slice."""
        tables = [
            TableInfo(
                name=f"t{i}",
                row_count=10,
                columns=[ColumnInfo(name="id", data_type="INTEGER", is_pk=True), ColumnInfo(name=f"c{i}", data_type="TEXT")],
            )
            for i in range(6)
        ]
        bundle = SchemaBundle(
            db_id="big", dialect="sqlite", ddl_hash="x1", tables=tables,
            join_edges=[JoinEdge(left_table=f"t{i}", left_column="id", right_table=f"t{(i + 1) % 6}", right_column="id") for i in range(5)],
        )
        retriever = HybridSchemaRetriever(embedder=None)
        for budget in (1, 2, 3, 5, 6):
            res = retriever.retrieve("t0 c0", bundle, value_index=None, max_candidate_tables=budget)
            assert 0 < len(res.candidate_tables) <= budget, f"budget {budget} violated: {len(res.candidate_tables)}"

    def test_retriever_cap_on_many_tables(self) -> None:
        tables = [
            TableInfo(
                name=f"big_{i}",
                row_count=5,
                columns=[ColumnInfo(name="id", data_type="INTEGER", is_pk=True), ColumnInfo(name="note", data_type="TEXT")],
            )
            for i in range(40)
        ]
        edges = [JoinEdge(left_table="big_0", left_column="id", right_table=f"big_{i}", right_column="id") for i in range(1, 5)]
        bundle = SchemaBundle(db_id="huge", dialect="sqlite", ddl_hash="h1", tables=tables, join_edges=edges)
        retriever = HybridSchemaRetriever(embedder=None)
        res = retriever.retrieve("big_0 note", bundle, value_index=None, max_candidate_tables=24)
        assert len(res.candidate_tables) <= 24
        assert any(t.name == "big_0" for t in res.candidate_tables)

    def test_retrieval_is_deterministic(self) -> None:
        tables = [
            TableInfo(name=f"tab{i}", row_count=5, columns=[ColumnInfo(name="id", data_type="INTEGER", is_pk=True)])
            for i in range(8)
        ]
        bundle = SchemaBundle(db_id="det", dialect="sqlite", ddl_hash="d1", tables=tables)
        retriever = HybridSchemaRetriever(embedder=None)
        r1 = retriever.retrieve("tab", bundle, value_index=None, max_candidate_tables=4)
        r2 = retriever.retrieve("tab", bundle, value_index=None, max_candidate_tables=4)
        assert [t.name for t in r1.candidate_tables] == [t.name for t in r2.candidate_tables]

    def test_small_schema_returns_all_tables(self, shop_bundle) -> None:
        retriever = HybridSchemaRetriever(embedder=None)
        res = retriever.retrieve("anything", shop_bundle, value_index=None, max_candidate_tables=24)
        assert len(res.candidate_tables) == len(shop_bundle.tables)
