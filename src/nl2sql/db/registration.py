"""Schema-only DDL parsing and read-only live registration for the canonical engine."""
from pathlib import Path
import hashlib
import sqlglot
from sqlglot import exp
from sqlalchemy.engine import make_url
from nl2sql.db.introspect import SchemaBundle,TableInfo,ColumnInfo,JoinEdge,introspect_database,compute_ddl_hash
from nl2sql.db.value_index import ValueIndex


def schema_from_ddl(ddl,db_id,dialect='sqlite'):
    if len(ddl)>2_000_000:raise ValueError('DDL resource bound exceeded')
    statements=sqlglot.parse(ddl,read=dialect)
    tables=[];edges=[];views=[]
    for statement in statements:
        if not isinstance(statement,exp.Create) or statement.kind not in ('TABLE','VIEW'):
            raise ValueError('Schema registration accepts CREATE TABLE/VIEW metadata only')
        schema=statement.this
        table=schema.this if isinstance(schema,exp.Schema) else schema
        if not isinstance(table,exp.Table) or table.db or table.catalog:
            raise ValueError('Expected one local table/view name')
        if statement.kind=='VIEW':views.append((table.name,statement));continue
        if not isinstance(schema,exp.Schema) or statement.expression is not None:
            raise ValueError('Explicit column definitions are required; CTAS is not supported')
        columns=[]
        for column in schema.expressions:
            if not isinstance(column,exp.ColumnDef):continue
            constraints=[type(c.kind).__name__ for c in column.args.get('constraints') or []]
            dtype=column.args.get('kind')
            columns.append(ColumnInfo(name=column.name,data_type=dtype.sql(dialect=dialect) if dtype else 'UNKNOWN',
                nullable='NotNullColumnConstraint' not in constraints,
                is_pk='PrimaryKeyColumnConstraint' in constraints,
                is_unique='UniqueColumnConstraint' in constraints))
            for constraint in column.args.get('constraints') or []:
                reference=constraint.kind
                if isinstance(reference,exp.Reference):
                    target=reference.this
                    if isinstance(target,exp.Schema) and len(target.expressions)==1:
                        edges.append(JoinEdge(left_table=table.name,left_column=column.name,
                            right_table=target.this.name,right_column=target.expressions[0].name))
        for key in schema.find_all(exp.PrimaryKey):
            members={c.name for c in key.expressions}
            for column in columns:
                if column.name in members:column.is_pk=True;column.nullable=False
        for foreign in schema.find_all(exp.ForeignKey):
            target=foreign.args['reference'].this
            if not isinstance(target,exp.Schema) or len(foreign.expressions)!=len(target.expressions):
                raise ValueError('Foreign-key column arity mismatch')
            for left,right in zip(foreign.expressions,target.expressions):
                edges.append(JoinEdge(left_table=table.name,left_column=left.name,right_table=target.this.name,right_column=right.name))
        tables.append(TableInfo(name=table.name,columns=columns))
    names={table.name.casefold() for table in tables}
    if len(names)!=len(tables):raise ValueError('Duplicate schema table')
    for name,view in views:
        query=view.expression
        if not isinstance(query,(exp.Select,exp.SetOperation)):raise ValueError('Expected read-only view definition')
        # Named outputs only; unknown SQL types stay explicitly UNKNOWN.
        outputs=query.named_selects
        if not outputs or '*' in outputs:raise ValueError('View DDL requires named output columns')
        if name.casefold() in names:raise ValueError('Duplicate schema relation')
        names.add(name.casefold())
        tables.append(TableInfo(name=name,columns=[ColumnInfo(name=n,data_type='UNKNOWN') for n in outputs]))
    bundle=SchemaBundle(db_id=db_id,dialect=dialect,ddl_hash=hashlib.sha256(ddl.encode()).hexdigest(),tables=tables,join_edges=edges)
    for edge in edges:
        left=bundle.get_table(edge.left_table);right=bundle.get_table(edge.right_table)
        if not left or not right or not left.get_column(edge.left_column) or not right.get_column(edge.right_column):
            raise ValueError('Foreign key references an unknown schema column')
    return bundle


def register_live_database(engine,db_id,connection_url,cache_dir,**kwargs):
    if not db_id or db_id in ('.','..') or Path(db_id).name!=db_id or '\\' in db_id:
        raise ValueError('db_id must be a simple name')
    folder=Path(cache_dir)/db_id;path=folder/'schema_bundle.json'
    live_hash=compute_ddl_hash(connection_url)
    bundle=SchemaBundle.load(path) if path.exists() else None
    if bundle is None or bundle.ddl_hash!=live_hash:
        bundle=introspect_database(connection_url,db_id=db_id);bundle.save(path)
    index=ValueIndex(folder/'value_index.sqlite')
    if not index.is_built_for(bundle.ddl_hash):index.build_from_db(connection_url,bundle)
    url=make_url(connection_url)
    sqlite_path=Path(url.database) if url.get_backend_name()=='sqlite' and url.database else None
    engine.register_schema(bundle,sqlite_path=sqlite_path,value_index=index,**kwargs)
    return bundle
