"""Typed schema and value slots for supervised, database-independent SELECT plans."""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

from nl2sql.db.introspect import SchemaBundle


@lru_cache(maxsize=512)
def _template(sql: str) -> exp.Expression:
    return sqlglot.parse_one(sql, read="sqlite")


@dataclass(frozen=True)
class QueryPlan:
    sql: str
    owners: tuple[int, ...]
    value_columns: tuple[int, ...]
    joins: tuple[tuple[int, int], ...]
    table_count: int

    def bind(self, tables: tuple[str, ...], columns: tuple[str, ...],
             values: tuple[str, ...], limit: int | None = None) -> str:
        if (len(tables) != self.table_count or len(columns) != len(self.owners)
                or len(values) != len(self.value_columns)):
            raise ValueError("Incomplete query-plan binding")
        tree = _template(self.sql).copy()
        for node in tree.find_all(exp.Table):
            node.set("this", exp.to_identifier(tables[int(node.name[1:])], quoted=True))
        for node in list(tree.find_all(exp.Column)):
            slot = int(node.name[1:])
            node.replace(exp.column(columns[slot], table=tables[self.owners[slot]], quoted=True))
        for node in list(tree.find_all(exp.Placeholder)):
            if node.name == "row_limit":
                if limit is None or limit < 1:
                    raise ValueError("A positive row limit is required")
                node.replace(exp.Literal.number(limit))
            else:
                value = values[int(node.name[1:])]
                if node.name.startswith("s"):
                    node.replace(exp.Literal.string(value))
                elif re.fullmatch(r"-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", value):
                    node.replace(exp.Literal.number(value))
                else:
                    raise ValueError("Invalid numeric binding")
        return tree.sql(dialect="sqlite")


@dataclass(frozen=True)
class LabeledPlan:
    plan: QueryPlan
    tables: tuple[str, ...]
    columns: tuple[str, ...]


def abstract_query(sql: str, bundle: SchemaBundle) -> LabeledPlan | None:
    """Extract a plan from a single SELECT scope. Unsupported labels map to abstention."""
    try:
        statements = sqlglot.parse(sql, read="sqlite")
    except (ParseError, sqlglot.errors.TokenError):
        return None
    if len(statements) != 1 or not isinstance(statements[0], exp.Select):
        return None
    tree = statements[0]
    if (len(list(tree.find_all(exp.Select))) != 1 or tree.find(exp.Window, exp.Placeholder, exp.Parameter)
            or any(not isinstance(star.parent, exp.Count) for star in tree.find_all(exp.Star))):
        return None
    table_nodes = list(tree.find_all(exp.Table))
    if not 1 <= len(table_nodes) <= 4:
        return None
    tables, aliases = [], {}
    for i, node in enumerate(table_nodes):
        table = bundle.get_table(node.name)
        if table is None or table in tables or node.db or node.catalog or not isinstance(node.this, exp.Identifier):
            return None
        tables.append(table)
        aliases[node.alias_or_name.casefold()] = i

    owners, columns, indices, node_slots = [], [], {}, {}
    for node in tree.find_all(exp.Column):
        if node.table:
            idx = aliases.get(node.table.casefold())
        else:
            matches = [i for i, table in enumerate(tables) if table.get_column(node.name)]
            idx = matches[0] if len(matches) == 1 else None
        col = tables[idx].get_column(node.name) if idx is not None else None
        if col is None:
            return None
        key = (idx, col.name)
        if key not in indices:
            indices[key] = len(columns)
            owners.append(idx)
            columns.append(col.name)
        node_slots[id(node)] = indices[key]

    joins = []
    for join in tree.args.get("joins", []):
        on = join.args.get("on")
        if on is None:
            return None
        for pred in on.flatten() if isinstance(on, exp.And) else [on]:
            if not isinstance(pred, exp.EQ) or not all(id(x) in node_slots for x in (pred.this, pred.expression)):
                return None
            left, right = node_slots[id(pred.this)], node_slots[id(pred.expression)]
            if owners[left] == owners[right]:
                return None
            joins.append((left, right))

    value_columns = []
    for node in list(tree.find_all(exp.Literal)):
        parent = node.parent
        if isinstance(parent, exp.Limit) and node.is_int and int(node.this) > 0:
            if int(node.this) != 1:
                node.replace(exp.Placeholder(this="row_limit"))
        elif isinstance(parent, (exp.EQ, exp.NEQ, exp.LT, exp.LTE, exp.GT, exp.GTE)):
            other = parent.this if parent.expression is node else parent.expression
            if id(other) not in node_slots:
                return None
            value_columns.append(node_slots[id(other)])
            slot = len(value_columns) - 1
            node.replace(exp.Placeholder(this=("s" if node.is_string else "n") + str(slot)))
        else:
            return None
    for node in tree.find_all(exp.Column):
        slot = node_slots[id(node)]
        node.set("this", exp.to_identifier(f"c{slot}"))
        node.set("table", exp.to_identifier(f"t{owners[slot]}"))
    for i, node in enumerate(table_nodes):
        node.set("this", exp.to_identifier(f"t{i}"))
        node.set("alias", None)
    for alias in list(tree.find_all(exp.Alias)):
        alias.replace(alias.this)
    for node in tree.walk():
        node.comments = None
    plan = QueryPlan(tree.sql(dialect="sqlite"), tuple(owners), tuple(value_columns), tuple(joins), len(tables))
    return LabeledPlan(plan, tuple(t.name for t in tables), tuple(columns))
