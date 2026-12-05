"""Deterministic compiler for V2 structural decisions; no semantic rewrites."""
from pydantic import BaseModel,Field
from nl2sql.v2.ir import QueryIR,IRValidationError
SQLSecurityError=IRValidationError

class CompiledSQL(BaseModel):
    sql:str
    used_tables:list[str]=Field(default_factory=list)

def compile_and_validate_sql(sql,bundle,target_dialect=None,allowed_tables=None,allowed_columns=None,default_limit=None):
    if default_limit is not None:
        raise SQLSecurityError("SQL LIMIT must be an explicit structural decision")
    ir=QueryIR.from_sql(sql,bundle)
    compiled=ir.compile(bundle,dialect=target_dialect,allowed_tables=allowed_tables,allowed_columns=allowed_columns)
    import sqlglot
    from sqlglot import exp
    from sqlglot.optimizer.scope import traverse_scope
    tree=sqlglot.parse_one(compiled,read=target_dialect or bundle.dialect)
    tables={bundle.get_table(source.name).name for scope in traverse_scope(tree) for source in scope.sources.values()
            if isinstance(source,exp.Table) and bundle.get_table(source.name)}
    return CompiledSQL(sql=compiled,used_tables=sorted(tables))
