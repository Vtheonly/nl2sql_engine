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


def dynamic_candidates(question, bundle, values=(), max_span_words=8):
    """Enumerate lexical spans; no semantic interpretation or gold literals.

    Candidate caps are explicit resource errors rather than silent truncation.
    Indexed values must be supplied by the caller with dataset/privacy authority.
    """
    result, seen = [], set()
    def add(kind, value, text, node=-1, span=None):
        key = (kind, str(value))
        if key not in seen:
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
                    value=Decimal(cleaned.replace(',',''))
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


def targets(ir, candidates):
    lookup={(x.kind,str(x.value)):i for i,x in enumerate(candidates)}
    actions,pointers=[],[]
    def emit(action,pointer=-100):
        actions.append(ACTION_ID[action]); pointers.append(pointer)
    def visit(x):
        if isinstance(x, Node):
            emit('NODE:'+x.production)
            for field,value in x.fields.items():
                emit('FIELD:'+field); visit(value)
            emit('END_NODE')
        elif isinstance(x,list):
            emit('LIST')
            for item in x: visit(item)
            emit('END_LIST')
        else:
            pointer=lookup.get((x.kind,str(x.value)))
            if pointer is None:
                raise IRValidationError(f'ungrounded_{x.kind}:{x.value}')
            emit('LEAF:'+x.kind,pointer)
    visit(ir.root)
    return actions,pointers


class GrammarState:
    """Bounded pushdown grammar shared by teacher forcing and beam search."""
    def __init__(self,max_actions=2048,max_depth=64):
        self.stack=[]
        self.root=None
        self.expect=True
        self.steps=0
        self.max_actions,self.max_depth=max_actions,max_depth

    @property
    def complete(self):
        return self.root is not None and not self.stack and not self.expect

    def legal(self):
        if self.steps>=self.max_actions or self.complete:
            return []
        if self.expect:
            if not self.stack:
                return [ACTION_ID['NODE:'+n] for n in ('Select','Union','Intersect','Except')]
            parent=self.stack[-1]
            field=parent.get('field')
            production=parent.get('production')
            if production=='Select' and field=='distinct':
                names=['NODE:Distinct']
            elif production=='Identifier' and field=='this':
                names=['LEAF:identifier']
            elif production=='Literal' and field=='this':
                names=['LEAF:string','LEAF:number']
            elif field in ('quoted','is_string','recursive','desc','nulls_first','distinct','safe'):
                names=['LEAF:bool']
            elif production=='DataType' and field=='this':
                names=['LEAF:dtype']
            elif field in ('kind','side','start_side','end_side','unit','exclude'):
                names=['LEAF:enum']
            else:
                names=[n for n in ACTION_NAMES if n.startswith(('NODE:','LEAF:'))]+['LIST']
            return [ACTION_ID[n] for n in names if len(self.stack)<self.max_depth or not n.startswith(('NODE:','LIST'))]
        top=self.stack[-1]
        if top['type']=='list':
            return [ACTION_ID[n] for n in ACTION_NAMES if n.startswith('NODE:')]+[ACTION_ID['END_LIST']]
        cls=CLASSES[top['production']]
        fields=top['fields']
        names=['FIELD:'+f for f in cls.arg_types if f not in fields]
        required={k for k,v in cls.arg_types.items() if v}
        if required.issubset(fields):
            names.append('END_NODE')
        return [ACTION_ID[n] for n in names]

    def terminal_indices(self, action, candidates):
        name = ACTION_NAMES[action]
        if not name.startswith('LEAF:'):
            return []
        expected = None
        top = self.stack[-1]
        if top.get('production') == 'Literal' and top.get('field') == 'is_string':
            value = top['fields'].get('this')
            if isinstance(value, Leaf):
                expected = value.kind == 'string'
        return [i for i,c in enumerate(candidates) if c.kind == name[5:] and
                (expected is None or c.value == expected)]

    def _attach(self,value):
        if not self.stack:
            self.root=value
        elif self.stack[-1]['type']=='list':
            self.stack[-1]['items'].append(value)
        else:
            top=self.stack[-1]
            top['fields'][top.pop('field')]=value
        self.expect=False

    def advance(self,action,pointer=-100,candidates=()):
        if action not in self.legal():
            raise IRValidationError('Illegal grammar action')
        self.steps+=1
        name=ACTION_NAMES[action]
        if name.startswith('NODE:'):
            self.stack.append({'type':'node','production':name[5:],'fields':{}})
            self.expect=False
        elif name.startswith('FIELD:'):
            self.stack[-1]['field']=name[6:]; self.expect=True
        elif name=='LIST':
            self.stack.append({'type':'list','items':[]}); self.expect=False
        elif name=='END_LIST':
            self._attach(self.stack.pop()['items'])
        elif name=='END_NODE':
            top=self.stack.pop(); self._attach(Node(top['production'],top['fields']))
        elif name.startswith('LEAF:'):
            if pointer not in self.terminal_indices(action,candidates):
                raise IRValidationError('Invalid typed terminal pointer')
            self._attach(Leaf(name[5:],candidates[pointer].value))

    def ir(self):
        if not self.complete:
            raise IRValidationError('Incomplete query construction')
        return QueryIR(self.root)
