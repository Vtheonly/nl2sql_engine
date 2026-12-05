"""Expression-production actions with dynamic, typed terminal pointers."""
from __future__ import annotations
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from nl2sql.v2.ir import CLASSES, ENUMS, Leaf, Node, QueryIR, IRValidationError

LEAF_KINDS = ('identifier', 'string', 'number', 'enum', 'dtype', 'int', 'bool', 'float')
ACTION_NAMES = (['BOS', 'END_NODE', 'LIST', 'END_LIST'] +
                ['NODE:'+n for n in sorted(CLASSES)] +
                ['FIELD:'+f for f in sorted({f for c in CLASSES.values() for f in c.arg_types})] +
                ['LEAF:'+k for k in LEAF_KINDS])
ACTION_ID = {x:i for i,x in enumerate(ACTION_NAMES)}


@dataclass(frozen=True)
class Candidate:
    kind: str
    value: object
    text: str
    node: int = -1
    span: tuple[int,int] | None = None


def dynamic_candidates(question, bundle, values=(), max_span_words=8,max_candidates=65536):
    """Enumerate lexical spans; no semantic interpretation or gold literals.

    Candidate caps are explicit resource errors rather than silent truncation.
    Indexed values must be supplied by the caller with dataset/privacy authority.
    """
    result, seen = [], set()
    def add(kind, value, text, node=-1, span=None):
        key = (kind, str(value), node if kind == 'identifier' and node >= 0 else -1)
        if key not in seen:
            if len(result)>=max_candidates:raise IRValidationError("candidate_resource_bound")
            result.append(Candidate(kind, value, text, node, span))
            seen.add(key)
    node=0
    for table in bundle.tables:
        add('identifier', table.name, f'table {table.name} {table.comment or ""}', node)
        node += 1
        for col in table.columns:
            add('identifier', col.name, f'column {table.name}.{col.name} {col.data_type} {col.business_description or col.comment or ""}', node)
            node += 1
    # Scope symbols, independent of any database name vocabulary. Unseen custom
    # aliases not in this pool/question are reported as uncovered supervision.
    for alias in [f'{prefix}{i}' for prefix in ('c','a') for i in range(64)]:
        add('identifier', alias, f'scope symbol {alias}')
    for value in values:
        add('string', str(value), f'indexed value {value}')
    words=[]
    cursor=0
    for word in question.split():
        start=question.find(word,cursor); end=start+len(word); cursor=end
        words.append((start,end))
    for i,(start,_) in enumerate(words):
        for j in range(i,min(len(words),i+max_span_words)):
            end=words[j][1]
            text=question[start:end]
            add('string', text, f'question value {text}', span=(start,end))
            cleaned=text.strip('"\'.,?!;:')
            add('string', cleaned, f'question value {cleaned}', span=(start,end))
            if j==i:
                add('identifier', cleaned, f'question identifier {cleaned}', span=(start,end))
                try:
                    numeric=cleaned
                    if ',' in numeric:
                        groups=numeric.split(',')
                        if not (1<=len(groups[0].lstrip('+-'))<=3 and all(len(g)==3 and g.isdigit() for g in groups[1:])):
                            raise InvalidOperation
                        numeric=''.join(groups)
                    value=Decimal(numeric)
                    if value.is_finite():
                        add('number', str(value), f'number {value}', span=(start,end))
                except InvalidOperation:
                    pass
    for value in ('0','1'):
        add('number', value, f'structural constant {value}')
    for value in sorted(ENUMS):
        add('enum', value, f'grammar attribute {value}')
    from sqlglot import exp
    for value in exp.DataType.Type:
        add('dtype', value.value, f'SQL data type {value.value}')
    for value in (False,True):
        add('bool', value, f'boolean {value}')
    for i in range(16):
        add('int', i, f'structural integer {i}')
    return result


# Binding declarations precede references in the structural training sequence.
FIELD_ORDER={'Select':('with_','from_','joins','expressions'),
             'Union':('with_','this','expression'),'Intersect':('with_','this','expression'),
             'Except':('with_','this','expression'),'With':('recursive','expressions'),
             'CTE':('alias','this'),'Table':('this','alias'),
             'Subquery':('this','alias'),'Column':('table','this')}
QUERY={'Select','Union','Intersect','Except'}
RELATION={'Table','Subquery'}
SCALAR=set(CLASSES)-QUERY-{'With','CTE','From','Join','Where','Group','Having','Order','Limit','Offset',
                        'Identifier','Table','TableAlias','Distinct','WindowSpec','DataType'}
SCALAR.add('Subquery')
BOOL_FIELDS={'quoted','is_string','recursive','desc','nulls_first','safe','nested','unsigned',
             'with_timezone','materialized','nulls_excluded','by_name','global_','temporary','big_int'}
ENUM_FIELDS={'kind','side','start_side','end_side','exclude','over','method','pad_side','trim_collation'}
LIST_FIELDS={'expressions','partition_by','ifs','columns','joins'}
# A rule is (node productions, leaf types, list-item productions).
RULES={
 ('Select','expressions'):(set(),set(),SCALAR),('Select','from_'):({'From'},set(),None),
 ('Select','joins'):(set(),set(),{'Join'}),('Select','where'):({'Where'},set(),None),
 ('Select','group'):({'Group'},set(),None),('Select','having'):({'Having'},set(),None),
 ('Select','order'):({'Order'},set(),None),('Select','limit'):({'Limit'},set(),None),
 ('Select','offset'):({'Offset'},set(),None),('Select','with_'):({'With'},set(),None),
 ('Select','distinct'):({'Distinct'},set(),None),
 ('With','expressions'):(set(),set(),{'CTE'}),('CTE','alias'):({'TableAlias'},set(),None),
 ('CTE','this'):(QUERY,set(),None),('Subquery','this'):(QUERY,set(),None),
 ('Subquery','alias'):({'TableAlias'},set(),None),
 ('From','this'):(RELATION,set(),None),('Join','this'):(RELATION,set(),None),
 ('Join','using'):(set(),set(),{'Identifier'}),
 ('Table','this'):({'Identifier'},set(),None),('Table','alias'):({'TableAlias'},set(),None),
 ('TableAlias','this'):({'Identifier'},set(),None),('TableAlias','columns'):(set(),set(),{'Identifier'}),
 ('Column','this'):({'Identifier','Star'},set(),None),('Column','table'):({'Identifier'},set(),None),
 ('Identifier','this'):(set(),{'identifier'},None),('Literal','this'):(set(),{'string','number'},None),
 ('Boolean','this'):(set(),{'bool'},None),('DataType','this'):(set(),{'dtype'},None),
 ('Alias','alias'):({'Identifier'},set(),None),('Var','this'):(set(),{'enum'},None),
 ('Window','order'):({'Order'},set(),None),('Window','spec'):({'WindowSpec'},set(),None),
 ('Window','alias'):({'Identifier'},set(),None),('Order','expressions'):(set(),set(),{'Ordered'}),
 ('WindowSpec','start'):(SCALAR,{'enum','int'},None),('WindowSpec','end'):(SCALAR,{'enum','int'},None),
 ('Case','ifs'):(set(),set(),{'If'}),('Cast','to'):({'DataType'},set(),None),
 ('Exists','this'):(QUERY|{'Subquery'},set(),None),('In','query'):(QUERY|{'Subquery'},set(),None),
}


def field_rule(production,field):
    if (production,field) in RULES:return RULES[(production,field)]
    if production in {'Count','Sum','Avg','Min','Max'} and field=='this':return SCALAR|{'Distinct'},set(),None
    if production in QUERY-{'Select'} and field in ('this','expression'):return QUERY,set(),None
    if production in QUERY-{'Select'} and field!='distinct' and ('Select',field) in RULES:return RULES[('Select',field)]
    if production in QUERY and field=='with_':return {'With'},set(),None
    if field=='distinct' or field in BOOL_FIELDS:return set(),{'bool'},None
    if field in ENUM_FIELDS:return set(),{'enum'},None
    if field in LIST_FIELDS:return set(),set(),SCALAR
    if field in ('db','catalog'):return {'Identifier'},set(),None
    if field=='unit':return SCALAR,{'enum'},None
    return SCALAR,set(),None


def targets(ir,candidates,bundle=None):
    actions,pointers=[],[]
    state=GrammarState(bundle=bundle)
    def emit(action,value=None):
        ai=ACTION_ID[action];pointer=-100
        if action.startswith('LEAF:'):
            choices=state.terminal_indices(ai,candidates)
            pointer=next((i for i in choices if candidates[i].value==value),None)
            if pointer is None:raise IRValidationError(f'ungrounded_{action[5:]}:{value}')
        state.advance(ai,pointer,candidates)
        actions.append(ai);pointers.append(pointer)
    def visit(x):
        if isinstance(x,Node):
            emit('NODE:'+x.production)
            preferred=FIELD_ORDER.get(x.production,())
            fields=[f for f in preferred if f in x.fields]+[f for f in x.fields if f not in preferred]
            for field in fields:
                emit('FIELD:'+field);visit(x.fields[field])
            emit('END_NODE')
        elif isinstance(x,list):
            emit('LIST')
            for value in x:visit(value)
            emit('END_LIST')
        else:emit('LEAF:'+x.kind,x.value)
    visit(ir.root)
    return actions,pointers


def _identifier(value):
    return value.fields['this'].value if isinstance(value,Node) and value.production=='Identifier' else None


def _outputs(query):
    if not isinstance(query,Node):return None
    if query.production in ('Union','Intersect','Except'):return _outputs(query.fields.get('this'))
    if query.production=='Subquery':return _outputs(query.fields.get('this'))
    if query.production!='Select':return None
    names=[]
    for item in query.fields.get('expressions',[]):
        if not isinstance(item,Node):return None
        if item.production=='Alias':name=_identifier(item.fields.get('alias'))
        elif item.production=='Column':name=_identifier(item.fields.get('this'))
        else:return None
        if name:names.append(name)
    return names or None


class GrammarState:
    """Typed, scope-aware pushdown grammar shared by labels and beam search."""
    def __init__(self,max_actions=2048,max_depth=64,bundle=None,allowed_tables=None,allowed_columns=None):
        self.stack=[];self.root=None;self.expect=True;self.steps=0
        self.max_actions,self.max_depth=max_actions,max_depth
        self.bundle=bundle
        self.allowed_tables={t.casefold() for t in allowed_tables} if allowed_tables is not None else None
        self.allowed_columns={t.casefold():{c.casefold() for c in columns} for t,columns in allowed_columns.items()} if allowed_columns is not None else None
        self.table_nodes={};self.column_nodes={}
        if bundle:
            node=0
            for table in bundle.tables:
                self.table_nodes[node]=table.name;node+=1
                for column in table.columns:
                    self.column_nodes[node]=(table.name,column.name);node+=1

    def __deepcopy__(self,memo):
        import copy
        result=object.__new__(type(self));memo[id(self)]=result
        shared={'bundle','table_nodes','column_nodes','allowed_tables','allowed_columns'}
        for name,value in self.__dict__.items():
            setattr(result,name,value if name in shared else copy.deepcopy(value,memo))
        return result

    @property
    def complete(self):return self.root is not None and not self.stack and not self.expect

    def _rule(self):
        top=self.stack[-1]
        if top['type']=='list':return top['items_allowed'],set(),None
        return field_rule(top['production'],top.get('field'))

    def legal(self):
        if self.steps>=self.max_actions or self.complete:return []
        if self.expect:
            if not self.stack:nodes,leaves,items=QUERY,set(),None
            else:nodes,leaves,items=self._rule()
            names=['NODE:'+name for name in sorted(nodes) if name in CLASSES]+['LEAF:'+kind for kind in sorted(leaves)]
            if items is not None:names.append('LIST')
            return [ACTION_ID[name] for name in names if len(self.stack)<self.max_depth or not name.startswith(('NODE:','LIST'))]
        top=self.stack[-1]
        if top['type']=='list':
            names=['NODE:'+name for name in sorted(top['items_allowed']) if name in CLASSES]
            if top['items']:names.append('END_LIST')
            return [ACTION_ID[name] for name in names if len(self.stack)<self.max_depth or name=='END_LIST']
        cls=CLASSES[top['production']];fields=top['fields']
        names=['FIELD:'+field for field in cls.arg_types if field not in fields]
        required={field for field,needed in cls.arg_types.items() if needed}
        if top['production']=='Select':required.add('expressions')
        if required.issubset(fields):names.append('END_NODE')
        return [ACTION_ID[name] for name in names]

    def _ctes(self):
        found={}
        def collect(value):
            if isinstance(value,list):
                for item in value:collect(item)
            elif isinstance(value,Node):
                if value.production=='CTE':
                    alias=value.fields.get('alias');name=_identifier(alias.fields.get('this')) if alias else None
                    columns=[_identifier(c) for c in alias.fields.get('columns',[])] if alias else []
                    if name:found[name]=columns or _outputs(value.fields.get('this'))
                if value.production=='With':collect(value.fields.get('expressions',[]))
        for frame in self.stack:
            if frame['type']=='list':collect(frame['items'])
            else:
                collect(frame['fields'].get('with_'))
                if frame['production']=='With':collect(frame['fields'].get('expressions',[]))
                if frame['production']=='CTE':
                    recursive=any(f.get('production')=='With' and isinstance(f['fields'].get('recursive'),Leaf) and f['fields']['recursive'].value for f in self.stack)
                    if recursive:
                        alias=frame['fields'].get('alias')
                        if alias:
                            name=_identifier(alias.fields.get('this'))
                            if name:found[name]=[_identifier(c) for c in alias.fields.get('columns',[])] or _outputs(frame['fields'].get('this'))
        return found

    def _sources(self):
        sources={};ctes=self._ctes()
        def source(value):
            if not isinstance(value,Node):return
            if value.production in ('From','Join'):return source(value.fields.get('this'))
            if value.production not in ('Table','Subquery'):return
            alias=value.fields.get('alias')
            name=_identifier(alias.fields.get('this')) if alias else None
            if value.production=='Table':
                table=_identifier(value.fields.get('this'));name=name or table
                sources[name]=('derived',ctes[table]) if table in ctes else ('base',table)
            elif name:sources[name]=('derived',_outputs(value.fields.get('this')))
        for frame in self.stack:
            if frame.get('production')=='Select':
                source(frame['fields'].get('from_'))
                for join in frame['fields'].get('joins',[]):source(join)
                # While constructing JOIN ON, the current join's relation is bound.
            if frame.get('production')=='Join':source(frame['fields'].get('this'))
            if frame['type']=='list' and frame.get('field_owner')==('Select','joins'):
                for join in frame['items']:source(join)
        return sources

    def terminal_indices(self,action,candidates):
        name=ACTION_NAMES[action]
        if not name.startswith('LEAF:'):return []
        top=self.stack[-1];expected=None
        if top.get('production')=='Literal' and top.get('field')=='is_string':
            value=top['fields'].get('this')
            if isinstance(value,Leaf):expected=value.kind=='string'
        choices=[i for i,candidate in enumerate(candidates) if candidate.kind==name[5:] and (expected is None or candidate.value==expected)]
        if name!='LEAF:identifier' or not self.bundle:return choices
        # The surrounding Identifier is attached to its owning AST field next.
        if len(self.stack)<2:return choices
        owner=self.stack[-2]
        if owner['type']=='list':return choices
        role=(owner['production'],owner.get('field'))
        ctes=self._ctes();sources=self._sources()
        if role==('Table','this'):
            return [i for i in choices if (candidates[i].node in self.table_nodes and
                (self.allowed_tables is None or self.table_nodes[candidates[i].node].casefold() in self.allowed_tables))
                or (candidates[i].node<0 and candidates[i].value in ctes)]
        if role==('TableAlias','this'):
            return [i for i in choices if candidates[i].node<0 and str(candidates[i].value).startswith('a') and str(candidates[i].value)[1:].isdigit()]
        if role==('Alias','alias'):
            return [i for i in choices if str(candidates[i].value).startswith('c') and str(candidates[i].value)[1:].isdigit() or candidates[i].node in self.column_nodes]
        if role==('Column','table'):
            return [i for i in choices if candidates[i].value in sources]
        if role==('Column','this'):
            qualifier=_identifier(owner['fields'].get('table'))
            source=sources.get(qualifier)
            if source and source[0]=='base':
                table=source[1]
                return [i for i in choices if candidates[i].node in self.column_nodes and self.column_nodes[candidates[i].node][0].casefold()==table.casefold() and
                    (self.allowed_columns is None or self.column_nodes[candidates[i].node][1].casefold() in self.allowed_columns.get(table.casefold(),set()))]
            if source and source[0]=='derived' and source[1]:return [i for i in choices if candidates[i].value in source[1]]
        return choices

    def _attach(self,value):
        if not self.stack:self.root=value
        elif self.stack[-1]['type']=='list':self.stack[-1]['items'].append(value)
        else:
            top=self.stack[-1];top['fields'][top.pop('field')]=value
        self.expect=False

    def advance(self,action,pointer=-100,candidates=()):
        if action not in self.legal():
            location=(self.stack[-1].get('production'),self.stack[-1].get('field')) if self.stack else ('root',None)
            raise IRValidationError(f'Illegal typed grammar action:{ACTION_NAMES[action]}:{location}')
        self.steps+=1;name=ACTION_NAMES[action]
        if name.startswith('NODE:'):
            self.stack.append({'type':'node','production':name[5:],'fields':{}});self.expect=False
        elif name.startswith('FIELD:'):
            self.stack[-1]['field']=name[6:];self.expect=True
        elif name=='LIST':
            _,_,items=self._rule();owner=self.stack[-1]
            self.stack.append({'type':'list','items':[],'items_allowed':items,'field_owner':(owner.get('production'),owner.get('field'))});self.expect=False
        elif name=='END_LIST':self._attach(self.stack.pop()['items'])
        elif name=='END_NODE':
            top=self.stack.pop();self._attach(Node(top['production'],top['fields']))
        elif name.startswith('LEAF:'):
            if pointer not in self.terminal_indices(action,candidates):raise IRValidationError('Invalid scoped terminal pointer')
            self._attach(Leaf(name[5:],candidates[pointer].value))

    def ir(self):
        if not self.complete:raise IRValidationError('Incomplete query construction')
        return QueryIR(self.root)
