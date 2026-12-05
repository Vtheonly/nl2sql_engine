import sqlite3
import pytest
from nl2sql.db.introspect import SchemaBundle, TableInfo, ColumnInfo, JoinEdge
from nl2sql.v2.ir import QueryIR, IRValidationError, Leaf, Node
from nl2sql.v2.grammar import dynamic_candidates, targets, GrammarState


@pytest.fixture
def organization(tmp_path):
    path=tmp_path/'org.sqlite'
    conn=sqlite3.connect(path)
    conn.executescript('''CREATE TABLE employees(id INTEGER PRIMARY KEY,name TEXT,manager_id INTEGER,salary INTEGER,dept INTEGER);
    INSERT INTO employees VALUES(1,'Ada',NULL,100,1),(2,'Ben',1,60,1),(3,'Cy',2,40,2),(4,'Dee',1,80,2),(5,'Eve',NULL,30,2);
    CREATE TABLE departments(id INTEGER PRIMARY KEY,name TEXT);
    INSERT INTO departments VALUES(1,'Research'),(2,'Sales');''')
    conn.close()
    bundle=SchemaBundle(db_id='org',dialect='sqlite',ddl_hash='test',tables=[
        TableInfo(name='employees',columns=[ColumnInfo(name=n,data_type=t,is_pk=n=='id') for n,t in [('id','INTEGER'),('name','TEXT'),('manager_id','INTEGER'),('salary','INTEGER'),('dept','INTEGER')]]),
        TableInfo(name='departments',columns=[ColumnInfo(name='id',data_type='INTEGER',is_pk=True),ColumnInfo(name='name',data_type='TEXT')])],
        join_edges=[JoinEdge(left_table='employees',left_column='manager_id',right_table='employees',right_column='id'),JoinEdge(left_table='employees',left_column='dept',right_table='departments',right_column='id')])
    return path,bundle


CASES=[
 ('SELECT COUNT(DISTINCT dept) FROM employees',[(2,)]),
 ('SELECT name FROM employees WHERE salary>60 ORDER BY name',[('Ada',),('Dee',)]),
 ('SELECT e.name FROM employees e JOIN employees m ON e.manager_id=m.id WHERE m.name=\'Ada\' ORDER BY e.name',[('Ben',),('Dee',)]),
 ('SELECT name FROM employees WHERE salary>(SELECT AVG(salary) FROM employees) ORDER BY name',[('Ada',),('Dee',)]),
 ('SELECT e.name FROM employees e WHERE EXISTS(SELECT 1 FROM employees m WHERE m.id=e.manager_id) ORDER BY e.name',[('Ben',),('Cy',),('Dee',)]),
 ('SELECT dept,SUM(salary),COUNT(*) FROM employees GROUP BY dept HAVING SUM(salary)>100 ORDER BY dept',[(1,160,2),(2,150,3)]),
 ('SELECT name,ROW_NUMBER() OVER (ORDER BY salary DESC) FROM employees ORDER BY salary DESC',[('Ada',1),('Dee',2),('Ben',3),('Cy',4),('Eve',5)]),
 ('SELECT id FROM employees WHERE manager_id IS NULL UNION SELECT id FROM employees WHERE id=2 ORDER BY id',[(1,),(2,),(5,)]),
 ('WITH a AS (SELECT id FROM employees WHERE manager_id IS NULL), b AS (SELECT id FROM a) SELECT id FROM b ORDER BY id',[(1,),(5,)]),
 ('WITH RECURSIVE h(id) AS (SELECT id FROM employees WHERE manager_id=1 UNION ALL SELECT e.id FROM employees e JOIN h ON e.manager_id=h.id) SELECT id FROM h ORDER BY id',[(2,),(3,),(4,)]),
 ('SELECT name, SUM(salary) OVER (ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) FROM employees ORDER BY id',[('Ada',100),('Ben',160),('Cy',200),('Dee',280),('Eve',310)]),
 ('SELECT CASE WHEN salary>60 THEN 1 ELSE 0 END FROM employees ORDER BY id',[(1,),(0,),(0,),(1,),(0,)]),
]


@pytest.mark.parametrize('sql,expected',CASES)
def test_ir_execution_oracle_and_action_reconstruction(organization,sql,expected):
    path,bundle=organization
    ir=QueryIR.from_sql(sql,bundle)
    rebuilt=QueryIR.from_dict(ir.to_dict())
    compiled=rebuilt.compile(bundle)
    with sqlite3.connect(path) as conn:
        assert conn.execute(compiled).fetchall()==expected
    candidates=dynamic_candidates('Ada 60 100 2 1',bundle)
    actions,pointers=targets(ir,candidates)
    state=GrammarState()
    for action,pointer in zip(actions,pointers): state.advance(action,pointer,candidates)
    assert state.ir()==ir


@pytest.mark.parametrize('sql',[
 'DELETE FROM employees','SELECT 1; DROP TABLE employees',
 'WITH x AS (DELETE FROM employees RETURNING id) SELECT * FROM x',
 "SELECT load_extension('bad')",'SELECT * FROM missing','SELECT unknown FROM employees',
 'SELECT id FROM employees e JOIN departments d ON e.dept=d.id',
 'SELECT * FROM other.employees'])
def test_ir_rejects_unsafe_and_unbound_queries(organization,sql):
    with pytest.raises((ValueError,TypeError)):
        QueryIR.from_sql(sql,organization[1])


def test_allowed_columns_expand_stars_and_correlations(organization):
    bundle=organization[1]
    for sql in ['SELECT * FROM employees','SELECT salary FROM employees',
                'SELECT e.name FROM employees e WHERE EXISTS(SELECT 1 FROM departments d WHERE d.id=e.salary)']:
        with pytest.raises(IRValidationError,match='Column access denied'):
            QueryIR.from_sql(sql,bundle).compile(bundle,allowed_columns={'employees':['name'],'departments':['id']})
    with pytest.raises(IRValidationError,match='Table access denied'):
        QueryIR.from_sql('SELECT name FROM employees',bundle).compile(bundle,allowed_tables=['departments'])


def test_numeric_terminal_cannot_inject_sql(organization):
    ir=QueryIR(Node('Select',{'expressions':[Node('Literal',{'this':Leaf('number','1); DROP TABLE employees;--'),'is_string':Leaf('bool',False)})]}))
    with pytest.raises(IRValidationError,match='numeric literal'):
        ir.compile(organization[1])


def test_mixed_case_identifiers_are_grounded_without_gold_vocabulary():
    bundle=SchemaBundle(db_id='case',dialect='sqlite',ddl_hash='x',tables=[
        TableInfo(name='Faculty',columns=[ColumnInfo(name='Rank',data_type='TEXT')])])
    ir=QueryIR.from_sql('SELECT DISTINCT rank FROM faculty',bundle)
    actions,pointers=targets(ir,dynamic_candidates('List different ranks',bundle))
    assert actions and pointers
    assert '"Rank"' in ir.compile(bundle)


def test_select_distinct_is_an_expression_while_union_distinct_is_boolean(organization):
    bundle=organization[1]
    for sql in ['SELECT DISTINCT dept FROM employees','SELECT id FROM employees UNION SELECT id FROM employees']:
        ir=QueryIR.from_sql(sql,bundle);candidates=dynamic_candidates('List unique departments',bundle)
        actions,pointers=targets(ir,candidates);state=GrammarState()
        for action,pointer in zip(actions,pointers):state.advance(action,pointer,candidates)
        assert state.ir()==ir
