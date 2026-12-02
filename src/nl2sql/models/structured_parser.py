"""Discriminative plan selection and schema grounding. There is no token decoder."""
from __future__ import annotations

import hashlib
import itertools
import json
import re
import zlib
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn

from nl2sql.compiler.query_plan import QueryPlan, abstract_query
from nl2sql.db.introspect import SchemaBundle, TableInfo
from nl2sql.db.value_index import ValueMatch

FEATURES = 2048
FORMAT = "nl2sql-structured-v1"


def words(text: str) -> list[str]:
    return [w.casefold().removesuffix("s") if len(w) > 3 else w.casefold()
            for w in re.findall(r"[^\W_]+", text, re.UNICODE)]


def question_features(question: str, evidence: str = "") -> torch.Tensor:
    result = torch.zeros(FEATURES)
    for part, weight in ((question, 1.0), (evidence, 0.4)):
        tokens = words(part)[:256]
        phrases = tokens + [" ".join(pair) for pair in zip(tokens, tokens[1:])]
        for phrase in phrases:
            index = zlib.crc32(phrase.encode()) % FEATURES
            result[index] += weight
    return nn.functional.normalize(result, dim=0)


@dataclass
class Entry:
    plan: QueryPlan
    table_terms: list[list[str]]
    column_terms: list[list[str]]
    column_types: list[list[str]]


def type_family(dtype: str) -> str:
    dtype = dtype.casefold()
    if any(term in dtype for term in ("int", "real", "float", "double", "numeric", "decimal")):
        return "number"
    if any(term in dtype for term in ("char", "text", "clob", "string")):
        return "text"
    return dtype


def learn_catalog(records, caches, max_plans: int = 256):
    """Only the training split supplies templates and schema-name priors."""
    labeled = []
    for rec in records:
        bundle = caches[rec.db_id][0]
        labeled.append(abstract_query(rec.sql, bundle))
    frequencies = Counter(label.plan for label in labeled if label is not None)
    ranked = sorted(frequencies, key=lambda plan: (-frequencies[plan], plan.sql))[:max_plans]
    if not ranked:
        raise ValueError("Training split has no supported SELECT plans")
    priors = {plan: ([Counter() for _ in range(plan.table_count)],
                     [Counter() for _ in plan.owners], [set() for _ in plan.owners]) for plan in ranked}
    for rec, label in zip(records, labeled):
        if label is None or label.plan not in priors:
            continue
        tables, columns, types = priors[label.plan]
        bundle = caches[rec.db_id][0]
        for counts, name in zip(tables, label.tables):
            counts.update(set(words(name)))
        for slot, name in enumerate(label.columns):
            columns[slot].update(set(words(name)))
            table = bundle.get_table(label.tables[label.plan.owners[slot]])
            types[slot].add(type_family(table.get_column(name).data_type))
    entries = []
    for plan in ranked:
        tables, columns, types = priors[plan]
        def terms(counters):
            return [sorted(c, key=lambda term: (-c[term], term))[:24] for c in counters]
        entries.append(Entry(plan, terms(tables), terms(columns), [sorted(t) for t in types]))
    indices = {p: i+1 for i, p in enumerate(ranked)}
    labels = [indices.get(label.plan, 0) if label else 0 for label in labeled]
    return entries, labels


def _overlap(tokens: set[str], text: str, priors: list[str]) -> float:
    names = set(words(text))
    return len(tokens & names) + 0.35 * len(names.intersection(priors)) / max(1, len(names))**0.5


def _ground(entry, question, tables, edges, hits):
    plan = entry.plan
    if len(tables) < plan.table_count:
        return
    tokens = set(words(question))
    by_col = defaultdict(list)
    for hit in hits:
        by_col[(hit.table_name.casefold(), hit.column_name.casefold())].append(hit)
    table_beam = [(0.0, ())]
    for prior in entry.table_terms:
        choices = [(score + _overlap(tokens, t.name, prior), bound + (t.name,))
                   for score, bound in table_beam for t in tables if t.name not in bound]
        table_beam = sorted(choices, key=lambda x: (-x[0], x[1]))[:24]
    by_name = {t.name: t for t in tables}
    limit_match = re.search(r"\b(?:top|first|last|bottom|limit(?:ed)?(?: to)?)\s+(\d{1,8})\b", question, re.I)
    limit = int(limit_match[1]) if limit_match else None
    for table_score, names in table_beam:
        fixed = {}
        valid = True
        for a, b in plan.joins:
            links = edges.get((names[plan.owners[a]], names[plan.owners[b]]), ())
            if len(links) != 1:
                valid = False
                break
            for slot, name in zip((a, b), links[0]):
                if slot in fixed and fixed[slot] != name:
                    valid = False
                fixed[slot] = name
        if not valid:
            continue
        beam = [(table_score, ())]
        for i, owner in enumerate(plan.owners):
            table = by_name[names[owner]]
            choices = []
            for col in table.columns:
                if i in fixed and fixed[i] != col.name:
                    continue
                if type_family(col.data_type) not in entry.column_types[i]:
                    continue
                score = _overlap(tokens, col.name, entry.column_terms[i])
                if col.business_description:
                    score += 0.2 * len(tokens.intersection(words(col.business_description)))
                if i in plan.value_columns and not by_col.get((table.name.casefold(), col.name.casefold())):
                    continue
                for previous, bound in beam:
                    if any(c == col.name and plan.owners[j] == owner for j, c in enumerate(bound)):
                        continue
                    choices.append((previous + score, bound + (col.name,)))
            beam = sorted(choices, key=lambda x: (-x[0], x[1]))[:6]
            if not beam:
                break
        for score, cols in beam:
            value_options = []
            for slot in plan.value_columns:
                matches = by_col[(names[plan.owners[slot]].casefold(), cols[slot].casefold())]
                value_options.append(sorted(matches, key=lambda h: (-h.score, h.value))[:3])
            for values in itertools.islice(itertools.product(*value_options), 6):
                if ":row_limit" in plan.sql and not limit:
                    continue
                grounding = ((score + sum(min(1.0, h.score) for h in values))
                             / max(1, len(names) + len(cols) + len(values)))
                yield grounding, (names, cols, tuple(h.value for h in values), limit)



class StructuredParser(nn.Module):
    def __init__(self, entries: list[Entry] | None = None):
        super().__init__()
        self.entries = entries or []
        self.classifier = nn.Linear(FEATURES, len(self.entries) + 1)
        fingerprint = hashlib.sha256(json.dumps([asdict(e) for e in self.entries], sort_keys=True).encode()).digest()
        self.register_buffer("catalog_id", torch.tensor(list(fingerprint), dtype=torch.uint8))

    def load_state_dict(self, state_dict, *args, **kwargs):
        stored = state_dict.get("catalog_id")
        if stored is None or not torch.equal(self.catalog_id.cpu(), stored.cpu()):
            raise ValueError("Checkpoint belongs to a different parser or plan catalog; choose a new run directory")
        return super().load_state_dict(state_dict, *args, **kwargs)

    def forward(self, features):
        return self.classifier(features)

    @torch.inference_mode()
    def generate_candidates(self, source_text: str, bundle: SchemaBundle, tables: list[TableInfo],
                            value_matches: list[ValueMatch], num_candidates=4, *, question=None, evidence=""):
        if not self.entries or not tables or num_candidates < 1:
            return []
        question = question if question is not None else source_text.splitlines()[0].removeprefix("Question: ")
        features = question_features(question, evidence).to(self.classifier.weight.device)
        scores = self(features).float().log_softmax(dim=-1).cpu().tolist()
        edges = defaultdict(list)
        for edge in bundle.join_edges:
            for a, b, c, d in ((edge.left_table, edge.right_table, edge.left_column, edge.right_column),
                               (edge.right_table, edge.left_table, edge.right_column, edge.left_column)):
                if (c, d) not in edges[(a, b)]:
                    edges[(a, b)].append((c, d))
        bindings = []
        for i in sorted(range(1, len(scores)), key=lambda i: -scores[i])[:8]:
            if scores[i] <= scores[0]:
                break
            for grounding, slots in _ground(self.entries[i-1], question, tables, edges, value_matches):
                bindings.append((scores[i] + grounding, i-1, slots))
        # Only materialize the small number of SQL trees requested by the caller.
        candidates = []
        for _, index, slots in sorted(bindings, key=lambda item: -item[0]):
            try:
                sql = self.entries[index].plan.bind(*slots)
            except ValueError:
                continue
            if sql not in candidates:
                candidates.append(sql)
                if len(candidates) == num_candidates:
                    break
        return candidates

    def save_pretrained(self, directory):
        from safetensors.torch import save_file
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        metadata = {"format": FORMAT, "entries": [asdict(entry) for entry in self.entries]}
        (path / "config.json").write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
        save_file({k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}, path / "parser.safetensors")

    @classmethod
    def from_pretrained_dir(cls, directory, map_location="cpu"):
        from safetensors.torch import load_file
        path = Path(directory)
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        if config.get("format") != FORMAT:
            raise ValueError("Legacy decoder artifacts cannot be loaded. Train the structured parser in a new run directory.")
        entries = []
        for item in config["entries"]:
            p = item["plan"]
            plan = QueryPlan(p["sql"], tuple(p["owners"]), tuple(p["value_columns"]),
                             tuple(tuple(edge) for edge in p["joins"]), p["table_count"])
            entries.append(Entry(plan, item["table_terms"], item["column_terms"], item["column_types"]))
        model = cls(entries)
        model.load_state_dict(load_file(path / "parser.safetensors"))
        return model.to(map_location).eval()
