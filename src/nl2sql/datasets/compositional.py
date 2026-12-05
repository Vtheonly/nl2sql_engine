"""Independently checked synthetic supervision for underrepresented SQL structures.

These are gold training/evaluation records, never inference query templates.
Database families have fixed disjoint splits; expected rows come from Python graph
and relational oracles rather than from executing the reference SQL itself.
"""
from collections import Counter,defaultdict
import json
from pathlib import Path
import sqlite3
from nl2sql.artifacts.store import fingerprint,code_versions,atomic_json
from nl2sql.datasets.prepare import ExampleRecord,build_db_caches,extract_gold_schema_targets


def closure(edges,start):
    seen=set();pending=list(edges.get(start,()))
    while pending:
        node=pending.pop()
        if node in seen:continue
        seen.add(node);pending.extend(edges.get(node,()))
    return seen


def _build(folder):
    records=[]
    def database(name,ddl,split,cases):
        path=folder/f'compositional_{name}.sqlite'
        with sqlite3.connect(path) as connection:connection.executescript(ddl)
        for i,(question,sql,expected) in enumerate(cases):
            records.append({'id':f'compositional_{name}_{i}','source':'synthetic_compositional',
                'db_id':f'compositional_{name}','db_file':path.name,'split':split,
                'question':question,'sql':sql,'expected':[list(row) for row in expected],
                'difficulty':'compositional'})

    staff=[(1,'Ada',None),(2,'Ben',1),(3,'Cy',2),(4,'Dee',1),(5,'Eve',None)]
    children=defaultdict(list)
    for ident,_,manager in staff:
        if manager is not None:children[manager].append(ident)
    descendants=closure(children,1)
    database('organization',"""CREATE TABLE employees(id INTEGER PRIMARY KEY,name TEXT,manager_id INTEGER REFERENCES employees(id));
        INSERT INTO employees VALUES(1,'Ada',NULL),(2,'Ben',1),(3,'Cy',2),(4,'Dee',1),(5,'Eve',NULL);""",'train',[
        ('Find everyone below manager 1 in the reporting hierarchy, at any depth. Return names alphabetically.',
         'WITH RECURSIVE h(id) AS (SELECT id FROM employees WHERE manager_id=1 UNION ALL SELECT e.id FROM employees e JOIN h ON e.manager_id=h.id) SELECT e.name FROM employees e JOIN h ON e.id=h.id ORDER BY e.name',
         sorted((name,) for ident,name,_ in staff if ident in descendants)),
        ('Which employees report directly to manager 1? Show employee and manager names in employee-name order.',
         'SELECT e.name,m.name FROM employees e JOIN employees m ON e.manager_id=m.id WHERE m.id=1 ORDER BY e.name',
         sorted((name,'Ada') for _,name,manager in staff if manager==1))])

    cats=[(1,'Root',None,100),(2,'Camera',1,70),(3,'Drone',1,90),(4,'Lens',2,40),(5,'Games',None,10)]
    category_edges=defaultdict(list)
    for ident,_,parent,_ in cats:
        if parent is not None:category_edges[parent].append(ident)
    selected=closure(category_edges,1)
    ranks={}
    for parent in {x[2] for x in cats}:
        for rank,item in enumerate(sorted([x for x in cats if x[2]==parent],key=lambda x:(-x[3],x[0])),1):ranks[item[0]]=rank
    database('categories',"""CREATE TABLE categories(category_id INTEGER PRIMARY KEY,caption TEXT,parent_category INTEGER REFERENCES categories(category_id),cost INTEGER);
        INSERT INTO categories VALUES(1,'Root',NULL,100),(2,'Camera',1,70),(3,'Drone',1,90),(4,'Lens',2,40),(5,'Games',NULL,10);""",'train',[
        ('List all descendants of category 1, including descendants of its children, sorted by caption.',
         'WITH RECURSIVE tree(category_id) AS (SELECT category_id FROM categories WHERE parent_category=1 UNION ALL SELECT c.category_id FROM categories c JOIN tree t ON c.parent_category=t.category_id) SELECT c.caption FROM categories c JOIN tree t ON c.category_id=t.category_id ORDER BY c.caption',
         sorted((caption,) for ident,caption,_,_ in cats if ident in selected)),
        ('Within each parent group rank categories by descending cost, breaking ties by category ID. Show captions and ranks in category-ID order.',
         'SELECT caption,ROW_NUMBER() OVER (PARTITION BY parent_category ORDER BY cost DESC,category_id) FROM categories ORDER BY category_id',
         [(caption,ranks[ident]) for ident,caption,_,_ in cats])])

    names={1:'kit',2:'wheel',3:'frame',4:'bolt',5:'rim'}
    components={1:[(2,2),(3,1)],2:[(4,3),(5,1)],3:[(4,2)]}
    quantities=Counter()
    def explode(part,multiplier):
        for child,quantity in components.get(part,()):
            quantities[child]+=multiplier*quantity;explode(child,multiplier*quantity)
    explode(1,1)
    database('materials',"""CREATE TABLE parts(part_id INTEGER PRIMARY KEY,name TEXT);
        CREATE TABLE components(parent INTEGER REFERENCES parts(part_id),child INTEGER REFERENCES parts(part_id),quantity INTEGER,PRIMARY KEY(parent,child));
        INSERT INTO parts VALUES(1,'kit'),(2,'wheel'),(3,'frame'),(4,'bolt'),(5,'rim');
        INSERT INTO components VALUES(1,2,2),(1,3,1),(2,4,3),(2,5,1),(3,4,2);""",'train',[
        ('How many of each leaf part are needed for one unit of part 1? Account for quantities at every assembly level and sort by part name.',
         'WITH RECURSIVE required(part_id,qty) AS (SELECT child,quantity FROM components WHERE parent=1 UNION ALL SELECT c.child,r.qty*c.quantity FROM components c JOIN required r ON c.parent=r.part_id) SELECT p.name,SUM(r.qty) FROM required r JOIN parts p ON p.part_id=r.part_id WHERE NOT EXISTS(SELECT 1 FROM components c WHERE c.parent=p.part_id) GROUP BY p.name ORDER BY p.name',
         sorted((names[part],quantity) for part,quantity in quantities.items() if part not in components)),
        ('Which parts are used directly by kit 1? Return their names alphabetically.',
         'SELECT name FROM parts WHERE part_id IN (SELECT child FROM components WHERE parent=1) ORDER BY name',
         sorted((names[child],) for child,_ in components[1]))])

    package_names={1:'Service',2:'Transport',3:'Core',4:'Cache',5:'Leaf'}
    dependencies={1:[2,4],2:[3],3:[2],4:[5]}
    database('dependencies',"""CREATE TABLE packages(pkg INTEGER PRIMARY KEY,title TEXT);
        CREATE TABLE requires(pkg INTEGER REFERENCES packages(pkg),needs INTEGER REFERENCES packages(pkg),PRIMARY KEY(pkg,needs));
        INSERT INTO packages VALUES(1,'Service'),(2,'Transport'),(3,'Core'),(4,'Cache'),(5,'Leaf');
        INSERT INTO requires VALUES(1,2),(1,4),(2,3),(3,2),(4,5);""",'val',[
        ('Resolve every transitive dependency of package 1. Avoid repeated packages even if dependencies cycle, and sort titles.',
         'WITH RECURSIVE deps(pkg) AS (SELECT needs FROM requires WHERE pkg=1 UNION SELECT r.needs FROM requires r JOIN deps d ON r.pkg=d.pkg) SELECT p.title FROM packages p JOIN deps d ON p.pkg=d.pkg ORDER BY p.title',
         sorted((package_names[ident],) for ident in closure(dependencies,1))),
        ('How many distinct packages depend directly on package 2?',
         'SELECT COUNT(DISTINCT pkg) FROM requires WHERE needs=2',
         [(sum(2 in targets for targets in dependencies.values()),)])])

    people={1:'Alex',2:'Bea',3:'Cy',4:'Dana',5:'Eve'}
    parents={2:[1],3:[1],4:[2,3],5:[4]}
    database('family',"""CREATE TABLE people(person_id INTEGER PRIMARY KEY,full_name TEXT);
        CREATE TABLE parents(child INTEGER REFERENCES people(person_id),parent INTEGER REFERENCES people(person_id),PRIMARY KEY(child,parent));
        INSERT INTO people VALUES(1,'Alex'),(2,'Bea'),(3,'Cy'),(4,'Dana'),(5,'Eve');
        INSERT INTO parents VALUES(2,1),(3,1),(4,2),(4,3),(5,4);""",'test',[
        ('Who are all ancestors of person 5? Show each full name once in alphabetical order.',
         'WITH RECURSIVE ancestors(id) AS (SELECT parent FROM parents WHERE child=5 UNION SELECT p.parent FROM parents p JOIN ancestors a ON p.child=a.id) SELECT p.full_name FROM people p JOIN ancestors a ON p.person_id=a.id ORDER BY p.full_name',
         sorted((people[ident],) for ident in closure(parents,5))),
        ('Which person IDs are ancestors of both person 4 and person 5? Sort the IDs.',
         'WITH RECURSIVE a(id) AS (SELECT parent FROM parents WHERE child=4 UNION SELECT p.parent FROM parents p JOIN a ON p.child=a.id),b(id) AS (SELECT parent FROM parents WHERE child=5 UNION SELECT p.parent FROM parents p JOIN b ON p.child=b.id) SELECT id FROM a INTERSECT SELECT id FROM b ORDER BY id',
         [(ident,) for ident in sorted(closure(parents,4)&closure(parents,5))])])

    points={1:'A',2:'B',3:'C',4:'D'}
    roads={1:[(2,5),(4,20)],2:[(3,2),(4,9)],3:[(1,2),(4,4)]}
    best={};frontier=[(1,0)]
    for _ in range(3):
        following=[]
        for node,cost in frontier:
            for target,distance in roads.get(node,()):
                total=cost+distance;best[target]=min(best.get(target,float('inf')),total);following.append((target,total))
        frontier=following
    two_hop=sorted((points[transfer],distance+second) for transfer,distance in roads[1] for destination,second in roads.get(transfer,()) if destination==4)
    database('roads',"""CREATE TABLE stations(point_id INTEGER PRIMARY KEY,label TEXT);
        CREATE TABLE routes(src INTEGER REFERENCES stations(point_id),dst INTEGER REFERENCES stations(point_id),km INTEGER,PRIMARY KEY(src,dst));
        INSERT INTO stations VALUES(1,'A'),(2,'B'),(3,'C'),(4,'D');
        INSERT INTO routes VALUES(1,2,5),(1,4,20),(2,3,2),(2,4,9),(3,1,2),(3,4,4);""",'test',[
        ('From station 1, find the minimum distance to every other station using at most 3 connections. Sort by station label.',
         'WITH RECURSIVE paths(node,dist,hops) AS (SELECT dst,km,1 FROM routes WHERE src=1 UNION ALL SELECT r.dst,p.dist+r.km,p.hops+1 FROM paths p JOIN routes r ON r.src=p.node WHERE p.hops<3) SELECT s.label,MIN(p.dist) FROM paths p JOIN stations s ON s.point_id=p.node WHERE p.node<>1 GROUP BY s.label ORDER BY s.label',
         sorted((points[ident],cost) for ident,cost in best.items() if ident!=1)),
        ('Show transfer stations and total distance for routes from station 1 to station 4 with one intermediate station. Sort by transfer label.',
         'SELECT s.label,a.km+b.km FROM routes a JOIN routes b ON a.dst=b.src JOIN stations s ON s.point_id=a.dst WHERE a.src=1 AND b.dst=4 ORDER BY s.label',two_hop)])
    atomic_json(folder/'records.json',records)


def load_compositional_corpus(work_dir,artifact_cache=None):
    from nl2sql.v2.runtime import bounded_execute
    from nl2sql.evaluation.evaluator import results_equivalent
    key=fingerprint(1,code_versions('datasets/compositional.py'))
    if artifact_cache:folder=artifact_cache.get('datasets/compositional-v2',key,_build)
    else:
        folder=Path(work_dir)/'compositional-v2'/key
        if not (folder/'records.json').exists():folder.mkdir(parents=True,exist_ok=True);_build(folder)
    rows=json.loads((folder/'records.json').read_text())
    paths={row['db_id']:folder/row['db_file'] for row in rows}
    caches=build_db_caches(paths,Path(work_dir)/'data/schema_caches',artifact_cache=artifact_cache)
    splits={'train':[],'val':[],'test':[]}
    for row in rows:
        path=paths[row['db_id']]
        ok,actual,_,reason=bounded_execute(path,row['sql'],timeout=1.)
        if not ok or not results_equivalent(row['sql'],[tuple(v) for v in row['expected']],actual):
            raise ValueError(f"Compositional oracle failed: {row['id']} ({reason})")
        tables,columns=extract_gold_schema_targets(row['sql'],caches[row['db_id']][0])
        record=ExampleRecord(**{k:v for k,v in row.items() if k not in ('db_file','split','expected')},
                             db_path=path,gold_tables=tables,gold_columns=columns)
        splits[row['split']].append(record)
    return splits,caches
