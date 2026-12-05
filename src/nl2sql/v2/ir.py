"""Versioned structural SQL IR and deterministic, scope-aware safety boundary.

The IR records individual expression productions and typed leaves, never whole
query classes. SQLGlot supplies dialect grammar and scope resolution; it never
interprets a natural-language question.
"""
from __future__ import annotations
from dataclasses import dataclass
import json
from decimal import Decimal, InvalidOperation
from typing import Any
import sqlglot
from sqlglot import exp
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer.scope import traverse_scope
from nl2sql.db.introspect import SchemaBundle
from nl2sql.v2 import IR_VERSION


class IRValidationError(ValueError):
    pass


# Explicit expression grammar, rather than arbitrary import paths or SQL text.
NODES = '''Select Union Intersect Except With CTE Subquery Table TableAlias Column
Identifier Star Alias From Join Where Group Having Order Ordered Limit Offset
Distinct And Or Not Paren EQ NEQ GT GTE LT LTE NullSafeEQ Add Sub Mul Div Mod Neg
Between In Like ILike Is Exists Literal Null Boolean Tuple Case If Cast DataType
Coalesce Count Sum Avg Min Max Abs Round Lower Upper Length Substring Trim
Date Time Timestamp DateAdd DateSub DateDiff Extract CurrentDate CurrentTimestamp
Window WindowSpec RowNumber Rank DenseRank Lag Lead FirstValue LastValue
Filter Array Bracket Concat DPipe SafeDivide Having Any All Collate Var'''.split()
CLASSES = {name: getattr(exp, name) for name in NODES if hasattr(exp, name)}
# Metadata strings are SQL grammar attributes, not linguistic rules.
ENUMS = {'INNER', 'LEFT', 'RIGHT', 'FULL', 'OUTER', 'CROSS', 'SEMI', 'ANTI',
         'ASC', 'DESC', 'ROWS', 'RANGE', 'GROUPS', 'UNBOUNDED', 'CURRENT ROW',
         'PRECEDING', 'FOLLOWING', 'BOTH', 'LEADING', 'TRAILING', 'DAY', 'MONTH',
         'YEAR', 'WEEK', 'HOUR', 'MINUTE', 'SECOND', 'NO OTHERS', 'TIES', 'OVER'}


@dataclass(frozen=True)
class Leaf:
    kind: str
    value: Any


@dataclass(frozen=True)
class Node:
    production: str
    fields: dict[str, Any]


def _from_expression(e):
    if isinstance(e, exp.Expression):
        if type(e).__name__ not in CLASSES:
            raise IRValidationError(f'unsupported_production:{type(e).__name__}')
        fields = {}
        for key, value in e.args.items():
            if value is None or value == []:
                continue
            if isinstance(value, str):
                kind = ('identifier' if isinstance(e, exp.Identifier) else
                        'string' if isinstance(e, exp.Literal) and e.is_string else
                        'number' if isinstance(e, exp.Literal) else 'enum')
                fields[key] = Leaf(kind, value)
            elif isinstance(value, exp.DataType.Type):
                fields[key] = Leaf('dtype', value.value)
            else:
                fields[key] = _from_expression(value)
        return Node(type(e).__name__, fields)
    if isinstance(e, list):
        return [_from_expression(x) for x in e]
    if type(e) in (int, bool, float):
        return Leaf(type(e).__name__, e)
    raise IRValidationError(f'unsupported_leaf:{type(e).__name__}')


def _to_expression(value, depth=0, budget=None):
    if budget is None:
        budget = [4096]
    budget[0] -= 1
    if depth > 64 or budget[0] < 0:
        raise IRValidationError('IR resource limit')
    if isinstance(value, Leaf):
        if value.kind == 'dtype':
            return exp.DataType.Type(value.value)
        if value.kind == 'enum' and value.value not in ENUMS:
            raise IRValidationError(f'unsupported_enum:{value.value}')
        if value.kind not in {'identifier', 'string', 'number', 'enum', 'dtype', 'int', 'bool', 'float'}:
            raise IRValidationError('Unknown leaf type')
        if value.kind in {'int', 'bool', 'float'} and type(value.value).__name__ != value.kind:
            raise IRValidationError('Invalid primitive type')
        if value.kind in {'identifier', 'string', 'number', 'enum', 'dtype'} and not isinstance(value.value, str):
            raise IRValidationError('Invalid string terminal')
        if value.kind == 'number':
            try:
                if not Decimal(value.value).is_finite():
                    raise InvalidOperation
                # Numeric SQL leaves cannot contain exponent/cast/comment syntax.
                if any(c not in '0123456789.+-eE' for c in value.value):
                    raise InvalidOperation
            except InvalidOperation as exc:
                raise IRValidationError('Invalid numeric literal') from exc
        return value.value
    if isinstance(value, list):
        return [_to_expression(v, depth+1, budget) for v in value]
    if not isinstance(value, Node) or value.production not in CLASSES:
        raise IRValidationError('Unknown expression production')
    cls = CLASSES[value.production]
    if set(value.fields) - set(cls.arg_types):
        raise IRValidationError('Invalid expression field')
    result = cls(**{k: _to_expression(v, depth+1, budget) for k, v in value.fields.items()})
    errors = result.error_messages()
    if errors:
        raise IRValidationError('; '.join(errors))
    return result


def validate_expression(tree, bundle: SchemaBundle, allowed_tables=None, allowed_columns=None):
    if not isinstance(tree, (exp.Select, exp.SetOperation)):
        raise IRValidationError('Expected one read-only query')
    if any(c.db or c.catalog for c in tree.find_all(exp.Column)):
        raise IRValidationError('Cross-database column reference forbidden')
    # Unknown productions include every write/DDL/command and anonymous function.
    _from_expression(tree)
    allowed = {x.lower() for x in allowed_tables} if allowed_tables is not None else None
    for scope in traverse_scope(tree):
        for _, source in scope.sources.items():
            if isinstance(source, exp.Table):
                if source.db or source.catalog:
                    raise IRValidationError('Cross-database reference forbidden')
                table = bundle.get_table(source.name)
                if table is None:
                    raise IRValidationError(f'Unknown table:{source.name}')
                if allowed is not None and table.name.lower() not in allowed:
                    raise IRValidationError('Table access denied (RBAC)')
    schema = {t.name: {c.name: c.data_type for c in t.columns} for t in bundle.tables}
    try:
        # Validate unknown/ambiguous columns, CTE outputs and correlated references.
        qualified = qualify(tree.copy(), dialect=bundle.dialect, schema=schema,
                            validate_qualify_columns=True, quote_identifiers=True)
    except Exception as exc:
        raise IRValidationError(f'scope_or_type:{type(exc).__name__}') from exc
    if allowed_columns is not None:
        allowed_columns={name.casefold():columns for name,columns in allowed_columns.items()}
        for scope in traverse_scope(qualified):
            for column in scope.columns:
                source = scope.sources.get(column.table)
                # Resolve correlated references through their outer scopes.
                outer = scope.parent
                while source is None and outer is not None:
                    source = outer.sources.get(column.table)
                    outer = outer.parent
                if isinstance(source, exp.Table):
                    permitted = {c.lower() for c in allowed_columns.get(source.name.casefold(), [])}
                    if column.name.lower() not in permitted:
                        raise IRValidationError('Column access denied')
    return qualified


def restore_schema_spelling(tree,bundle):
    # SQLGlot normalizes identifiers by dialect. Restore the schema's exact
    # spelling before terminal supervision, including mixed-case benchmark DDL.
    for scope in traverse_scope(tree):
        for source in scope.sources.values():
            if isinstance(source, exp.Table):
                actual=bundle.get_table(source.name)
                if actual:
                    source.set('this',exp.to_identifier(actual.name,quoted=True))
        for column in scope.columns:
            owner=scope
            source=owner.sources.get(column.table)
            while source is None and owner.parent is not None:
                owner=owner.parent;source=owner.sources.get(column.table)
            if isinstance(source,exp.Table):
                table=bundle.get_table(source.name)
                actual=table.get_column(column.name) if table else None
                if actual:column.set('this',exp.to_identifier(actual.name,quoted=True))


def canonical_bindings(tree, bundle):
    """Alpha-rename SQL bindings; physical schema identifiers remain dynamic.

    Scope qualification resolves references before renaming. This is a compiler
    operation on gold/predicted SQL, never a natural-language interpretation.
    """
    restore_schema_spelling(tree,bundle)
    aliases = {}
    for alias in tree.find_all(exp.TableAlias):
        aliases.setdefault(alias.name, f'a{len(aliases)}')
    physical_columns = {c.name for t in bundle.tables for c in t.columns}
    outputs = {}
    for alias in tree.find_all(exp.Alias):
        if alias.alias not in physical_columns:
            outputs.setdefault(alias.alias, f'c{len(outputs)}')
    for alias in tree.find_all(exp.TableAlias):
        for column in alias.args.get('columns') or []:
            if column.name not in physical_columns:
                outputs.setdefault(column.name, f'c{len(outputs)}')
    physical_nodes = {id(source) for scope in traverse_scope(tree)
                      for source in scope.sources.values() if isinstance(source, exp.Table)}
    for table in tree.find_all(exp.Table):
        if id(table) not in physical_nodes and table.name in aliases:
            table.set('this', exp.to_identifier(aliases[table.name], quoted=True))
    for column in tree.find_all(exp.Column):
        if column.table in aliases:
            column.set('table', exp.to_identifier(aliases[column.table], quoted=True))
        if column.name in outputs:
            column.set('this', exp.to_identifier(outputs[column.name], quoted=True))
    for alias in tree.find_all(exp.TableAlias):
        alias.set('this', exp.to_identifier(aliases[alias.name], quoted=True))
        if alias.args.get('columns'):
            alias.set('columns', [exp.to_identifier(outputs.get(c.name,c.name),quoted=True)
                                  for c in alias.args['columns']])
    for alias in tree.find_all(exp.Alias):
        alias.set('alias', exp.to_identifier(outputs.get(alias.alias,alias.alias),quoted=True))
    return tree


@dataclass(frozen=True)
class QueryIR:
    root: Node
    version: int = IR_VERSION

    @classmethod
    def from_sql(cls, sql, bundle, dialect=None):
        if len(sql) > 100000:
            raise IRValidationError('SQL resource bound exceeded')
        try:
            statements = sqlglot.parse(sql, read=dialect or bundle.dialect)
        except (sqlglot.errors.SqlglotError,ValueError,RecursionError) as exc:
            raise IRValidationError('Invalid SQL syntax') from exc
        if len(statements) != 1 or statements[0] is None:
            raise IRValidationError('Expected exactly one statement')
        tree = statements[0]
        if sum(1 for _ in tree.walk()) > 4096:
            raise IRValidationError('SQL node resource bound exceeded')
        tree = canonical_bindings(validate_expression(tree, bundle), bundle)
        obj = cls(_from_expression(tree))
        _to_expression(obj.root)
        return obj

    def compile(self, bundle, dialect=None, allowed_tables=None, allowed_columns=None):
        if self.version != IR_VERSION:
            raise IRValidationError('Incompatible IR version')
        tree = _to_expression(self.root)
        qualified = validate_expression(tree, bundle, allowed_tables, allowed_columns)
        # Qualification makes bindings explicit without injecting limits/joins or
        # rewriting fanout, aggregation, predicates, or recursive UNION semantics.
        restore_schema_spelling(qualified,bundle)
        return qualified.sql(dialect=dialect or bundle.dialect)

    def to_dict(self):
        def encode(x):
            if isinstance(x, Node):
                return {'node': x.production, 'fields': {k: encode(v) for k,v in x.fields.items()}}
            if isinstance(x, Leaf):
                return {'leaf': x.kind, 'value': x.value}
            return [encode(v) for v in x]
        return {'version': self.version, 'root': encode(self.root)}

    @classmethod
    def from_dict(cls, data):
        def decode(x, depth=0):
            if depth > 64:
                raise IRValidationError('IR depth limit')
            if isinstance(x, list):
                return [decode(v, depth+1) for v in x]
            if 'node' in x:
                return Node(x['node'], {k: decode(v, depth+1) for k,v in x['fields'].items()})
            return Leaf(x['leaf'], x['value'])
        if data['version'] != IR_VERSION:
            raise IRValidationError('Incompatible IR version')
        obj = cls(decode(data['root']))
        _to_expression(obj.root)
        return obj
