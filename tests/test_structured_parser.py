from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sqlite3

import pytest
import sqlglot
import torch
from sqlglot import exp

from nl2sql.compiler.query_plan import abstract_query
from nl2sql.models.structured_parser import FEATURES, Entry, StructuredParser, question_features, type_family


@pytest.mark.parametrize("sql", [
    "SELECT COUNT(*) FROM tickets",
    "SELECT SUM(o.amount) FROM orders AS o",
    "SELECT c.state, SUM(o.amount) FROM orders o JOIN customers c ON o.customer_id=c.id GROUP BY c.state ORDER BY SUM(o.amount) DESC LIMIT 1",
    "SELECT DISTINCT name FROM customers ORDER BY name",
    "SELECT MIN(amount), MAX(amount), AVG(amount) FROM orders",
    "SELECT COUNT(DISTINCT customer_id) FROM orders",
    "SELECT amount FROM orders WHERE amount > 50",
    "SELECT name FROM customers WHERE state = 'CA'",
    "SELECT c.name FROM customers c JOIN tickets t ON c.id=t.customer_id WHERE t.status='open'",
    "SELECT id FROM orders ORDER BY amount DESC LIMIT 2",
])
def test_plan_round_trip_preserves_rows_and_order(sql, shop_db, shop_bundle):
    label = abstract_query(sql, shop_bundle)
    assert label is not None
    literals = [node.this for node in sqlglot.parse_one(sql).find_all(exp.Literal)
                if not isinstance(node.parent, exp.Limit)]
    bound = label.plan.bind(label.tables, label.columns, tuple(literals), limit=2)
    with sqlite3.connect(shop_db) as db:
        assert db.execute(sql).fetchall() == db.execute(bound).fetchall()


@pytest.mark.parametrize("sql", [
    "SELECT COUNT(*) FROM missing_table", "SELECT missing FROM orders",
    "SELECT id FROM orders JOIN customers ON orders.customer_id=customers.id",
    "SELECT * FROM orders", "SELECT id FROM orders UNION SELECT id FROM tickets",
    "SELECT MAX(x.id) FROM orders x JOIN orders y ON x.id=y.id",
    "SELECT id FROM orders WHERE customer_id IN (SELECT id FROM customers)",
    "SELECT id FROM orders LIMIT 0",
])
def test_unsupported_labels_are_explicit(sql, shop_bundle):
    assert abstract_query(sql, shop_bundle) is None


def test_typed_bindings_quote_literal_and_identifier(shop_bundle):
    label = abstract_query("SELECT name FROM customers WHERE name='Alice'", shop_bundle)
    result = label.plan.bind(('customer "list"',), ('full "name"',), ("O'Brien",))
    tree = sqlglot.parse_one(result, read="sqlite")
    assert tree.find(exp.Table).name == 'customer "list"'
    assert tree.find(exp.Column).name == 'full "name"'
    assert tree.find(exp.Literal).this == "O'Brien"


def test_numeric_and_missing_bindings_rejected(shop_bundle):
    label = abstract_query("SELECT amount FROM orders WHERE amount > 50", shop_bundle)
    with pytest.raises(ValueError, match="numeric"):
        label.plan.bind(label.tables, label.columns, ("unknown",))
    with pytest.raises(ValueError, match="Incomplete"):
        label.plan.bind((), label.columns, ("50",))


def _single_plan(sql, bundle):
    label = abstract_query(sql, bundle)
    tables = [bundle.get_table(name) for name in label.tables]
    types = [[type_family(tables[owner].get_column(name).data_type)]
             for owner, name in zip(label.plan.owners, label.columns)]
    entry = Entry(label.plan, [[name] for name in label.tables],
                  [[name] for name in label.columns], types)
    parser = StructuredParser([entry])
    with torch.no_grad():
        parser.classifier.weight.zero_()
        parser.classifier.bias.copy_(torch.tensor([-1.0, 1.0]))
    return parser


def test_grounding_concurrent_requests_and_roundtrip(shop_db, shop_bundle, tmp_path):
    from nl2sql.db.value_index import ValueIndex
    parser = _single_plan("SELECT name FROM customers WHERE state='CA'", shop_bundle)
    idx = ValueIndex(tmp_path / "values.sqlite")
    idx.build_from_db(f"sqlite:///{shop_db.resolve()}", shop_bundle)
    parser.save_pretrained(tmp_path / "parser")
    restored = StructuredParser.from_pretrained_dir(tmp_path / "parser")
    def answer(state):
        q = f"Customer name from {state}"
        sqls = restored.generate_candidates(q, shop_bundle, shop_bundle.tables, idx.probe(q), 2)
        assert sqls == parser.generate_candidates(q, shop_bundle, shop_bundle.tables, idx.probe(q), 2)
        assert len(sqls) == len(set(sqls)) and 1 <= len(sqls) <= 2
        with sqlite3.connect(shop_db) as db:
            return db.execute(sqls[0]).fetchall()
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(answer, ["CA", "NY"] * 3)) == [[("Alice",)], [("Bob",)]] * 3
    assert not parser.generate_candidates("Unknown", shop_bundle, shop_bundle.tables, [])
    assert not parser.generate_candidates("Unknown", shop_bundle, [], [])


def test_catalog_fingerprint_guards_resume(shop_bundle):
    first = _single_plan("SELECT COUNT(*) FROM tickets", shop_bundle)
    second = _single_plan("SELECT SUM(amount) FROM orders", shop_bundle)
    with pytest.raises(ValueError, match="different parser"):
        second.load_state_dict(first.state_dict())


def test_abstention_and_finite_feature_budget(shop_bundle):
    model = _single_plan("SELECT COUNT(*) FROM tickets", shop_bundle)
    with torch.no_grad():
        model.classifier.bias[0] = 2.0
    assert model.generate_candidates("tickets", shop_bundle, shop_bundle.tables, []) == []
    features = question_features("tickets " * 10000)
    assert features.shape == (FEATURES,) and torch.isfinite(features).all()
    assert features.norm().item() == pytest.approx(1.0)
    assert model.classifier.weight.dtype == torch.float32
