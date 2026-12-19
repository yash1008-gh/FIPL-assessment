"""Deterministic vectorless indexes & persistence (`kb_index.json`):
- Field-weighted Okapi BM25Index
- 5 Inverted AttributeIndex maps (error_codes, erp_versions, config_keys, modules, keywords)
- build_index() / load_index() storing original past tickets & module notes unmodified
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set

from .text_utils import (
    error_code_prefix,
    error_code_prefix_to_module,
    extract_bigrams,
    extract_config_keys,
    extract_erp_versions,
    extract_error_codes,
    extract_hotfixes,
    normalize_module_hint,
    tokenize,
)

if TYPE_CHECKING:
    from .retrieval import HierarchicalKnowledgeTree

INDEX_FILENAME = "kb_index.json"
INDEX_SCHEMA_VERSION = "1.0"
ALL_MODULES = ("finance", "inventory", "sales", "procurement", "hr_payroll", "other")

DEFAULT_FIELD_WEIGHTS: Dict[str, float] = {
    "error_codes": 4.0,
    "subject": 2.5,
    "note_bullet": 2.5,
    "description": 2.0,
    "root_cause": 1.5,
    "solution": 1.2,
    "note_body": 1.2,
    "steps": 1.0,
}


@dataclass
class BM25Document:
    """Logical searchable unit (a past ticket or a module-note section/bullet)."""

    doc_key: str
    source_id: str
    source_type: str  # "ticket" | "module_note"
    text_snippet: str
    field_tokens: Dict[str, List[str]] = field(default_factory=dict)


class BM25Index:
    """Pure-Python field-weighted Okapi BM25 with deterministic JSON serialization."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_count: int = 0
        self.avgdl: float = 0.0
        self.doc_freqs: Dict[str, int] = {}
        self.docs: Dict[str, Dict[str, Any]] = {}

    def build(
        self,
        documents: List[BM25Document],
        field_weights: Dict[str, float] | None = None,
    ) -> None:
        weights = field_weights or DEFAULT_FIELD_WEIGHTS
        self.doc_freqs = {}
        self.docs = {}
        total_len = 0.0

        for doc in sorted(documents, key=lambda d: d.doc_key):
            tf: Dict[str, float] = {}
            doc_len = 0.0
            for field_name, tokens in sorted(doc.field_tokens.items()):
                w = weights.get(field_name, 1.0)
                if not tokens or w <= 0:
                    continue
                for tok in tokens:
                    tf[tok] = tf.get(tok, 0.0) + w
                    doc_len += w
            for tok in tf:
                self.doc_freqs[tok] = self.doc_freqs.get(tok, 0) + 1
            total_len += doc_len
            self.docs[doc.doc_key] = {
                "source_id": doc.source_id,
                "source_type": doc.source_type,
                "text_snippet": doc.text_snippet,
                "length": round(doc_len, 4),
                "tf": {k: round(v, 4) for k, v in sorted(tf.items())},
            }

        self.doc_count = len(self.docs)
        self.avgdl = (total_len / self.doc_count) if self.doc_count > 0 else 0.0

    def _idf(self, term: str) -> float:
        df = self.doc_freqs.get(term, 0)
        if df == 0 or self.doc_count == 0:
            return 0.0
        return math.log(1.0 + (self.doc_count - df + 0.5) / (df + 0.5))

    def search(self, query_tokens: List[str], top_k: int = 20) -> List[Dict[str, Any]]:
        if not query_tokens or self.doc_count == 0 or self.avgdl == 0.0:
            return []

        qtf: Dict[str, float] = {}
        for tok in query_tokens:
            qtf[tok] = min(3.0, qtf.get(tok, 0.0) + 1.0)

        by_source: Dict[str, Dict[str, Any]] = {}
        for doc_key, info in self.docs.items():
            tf_map: Dict[str, float] = info["tf"]
            dl: float = info["length"]
            if dl <= 0.0:
                continue
            score = 0.0
            matched_terms: List[str] = []
            denom_base = self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
            for term, q_weight in qtf.items():
                freq = tf_map.get(term, 0.0)
                if freq <= 0.0:
                    continue
                score += (
                    self._idf(term)
                    * ((freq * (self.k1 + 1.0)) / (freq + denom_base))
                    * (1.0 + 0.25 * (q_weight - 1.0))
                )
                matched_terms.append(term)
            if score <= 0.0:
                continue

            source_id = info["source_id"]
            existing = by_source.get(source_id)
            if existing is None or score > existing["raw_score"]:
                by_source[source_id] = {
                    "source_id": source_id,
                    "source_type": info["source_type"],
                    "doc_key": doc_key,
                    "raw_score": score,
                    "matched_terms": sorted(set(matched_terms)),
                    "matched_snippet": info["text_snippet"],
                }

        if not by_source:
            return []

        ranked = sorted(by_source.values(), key=lambda x: (-x["raw_score"], x["source_id"]))
        results: List[Dict[str, Any]] = []
        for rank, item in enumerate(ranked[:top_k], start=1):
            # Absolute grounded score: avoids rank-1 max_score inflation on out-of-KB queries
            coverage = len(item["matched_terms"]) / max(1, len(qtf))
            sat = item["raw_score"] / (item["raw_score"] + 12.0)
            norm = round(min(1.0, 0.65 * sat + 0.35 * coverage), 6)
            results.append(
                {
                    "source_id": item["source_id"],
                    "source_type": item["source_type"],
                    "doc_key": item["doc_key"],
                    "rank": rank,
                    "raw_score": round(item["raw_score"], 6),
                    "score": norm,
                    "matched_terms": item["matched_terms"],
                    "matched_snippet": item["matched_snippet"],
                }
            )
        return results

    def to_dict(self) -> Dict[str, Any]:
        return {
            "k1": self.k1,
            "b": self.b,
            "doc_count": self.doc_count,
            "avgdl": round(self.avgdl, 6),
            "doc_freqs": dict(sorted(self.doc_freqs.items())),
            "docs": dict(sorted(self.docs.items())),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BM25Index":
        idx = cls(k1=float(data.get("k1", 1.5)), b=float(data.get("b", 0.75)))
        idx.doc_count = int(data.get("doc_count", 0))
        idx.avgdl = float(data.get("avgdl", 0.0))
        idx.doc_freqs = {str(k): int(v) for k, v in data.get("doc_freqs", {}).items()}
        idx.docs = dict(data.get("docs", {}))
        return idx


class AttributeIndex:
    """Five inverted Python indexes: error_codes, erp_versions, config_keys, modules, keywords."""

    def __init__(self) -> None:
        self.error_codes: Dict[str, List[str]] = {}
        self.error_code_prefixes: Dict[str, List[str]] = {}
        self.erp_versions: Dict[str, List[str]] = {}
        self.config_keys: Dict[str, List[str]] = {}
        self.modules: Dict[str, Dict[str, Any]] = {
            m: {
                "module_note_id": f"MOD-{m.upper()}" if m != "other" else None,
                "inferred_ticket_ids": [],
                "reported_ticket_ids": [],
            }
            for m in ALL_MODULES
        }
        self.keywords: Dict[str, List[List[Any]]] = {}

    @staticmethod
    def _add(mapping: Dict[str, Set[str]], key: str, source_id: str) -> None:
        if key:
            mapping.setdefault(key, set()).add(source_id)

    def build(
        self,
        tickets: List[Dict[str, Any]],
        inferred_modules: Dict[str, str],
        module_notes: Dict[str, Dict[str, Any]],
    ) -> None:
        err_map: Dict[str, Set[str]] = {}
        pref_map: Dict[str, Set[str]] = {}
        ver_map: Dict[str, Set[str]] = {}
        cfg_map: Dict[str, Set[str]] = {}
        kw_map: Dict[str, Dict[str, float]] = {}
        inferred_by_mod: Dict[str, Set[str]] = {m: set() for m in ALL_MODULES}
        reported_by_mod: Dict[str, Set[str]] = {m: set() for m in ALL_MODULES}

        for ticket in sorted(tickets, key=lambda t: t["ticket_id"]):
            tid = ticket["ticket_id"]
            blob = " ".join(
                str(ticket.get(k) or "")
                for k in ("subject", "description", "attachments_text", "root_cause", "solution")
            )
            steps_blob = " ".join(str(s) for s in (ticket.get("resolution_steps") or []))
            full_text = f"{blob} {steps_blob}".strip()

            codes: Set[str] = {str(c).upper() for c in (ticket.get("error_codes") or []) if c}
            codes.update(extract_error_codes(full_text))
            for code in codes:
                self._add(err_map, code, tid)
                self._add(pref_map, error_code_prefix(code), tid)

            for ver in extract_erp_versions(full_text):
                self._add(ver_map, ver, tid)
            for hf in extract_hotfixes(full_text):
                self._add(ver_map, hf, tid)
            for ck in extract_config_keys(full_text, ticket.get("config_keys")):
                self._add(cfg_map, ck, tid)

            inf_mod = inferred_modules.get(tid, "other")
            inferred_by_mod[inf_mod if inf_mod in inferred_by_mod else "other"].add(tid)
            rep_mod = normalize_module_hint(ticket.get("module"))
            if rep_mod and rep_mod in reported_by_mod:
                reported_by_mod[rep_mod].add(tid)

            subj_tokens = tokenize(str(ticket.get("subject") or ""), expand_synonyms=False)
            body_tokens = tokenize(
                " ".join(
                    str(ticket.get(k) or "")
                    for k in ("description", "attachments_text", "root_cause", "solution")
                )
                + " "
                + steps_blob,
                expand_synonyms=False,
            )
            for tok in set(subj_tokens):
                kw_map.setdefault(tok, {})[tid] = max(kw_map.get(tok, {}).get(tid, 0.0), 1.0)
            for tok in set(body_tokens):
                kw_map.setdefault(tok, {})[tid] = max(kw_map.get(tok, {}).get(tid, 0.0), 0.7)
            for bg in set(extract_bigrams(subj_tokens + body_tokens)):
                kw_map.setdefault(bg, {})[tid] = max(kw_map.get(bg, {}).get(tid, 0.0), 1.2)

        for mod_id, note in sorted(module_notes.items()):
            full_note_text = str(note.get("full_text") or "")
            for code in extract_error_codes(full_note_text):
                self._add(err_map, code, mod_id)
                self._add(pref_map, error_code_prefix(code), mod_id)
            for ver in extract_erp_versions(full_note_text):
                self._add(ver_map, ver, mod_id)
            for ck in extract_config_keys(full_note_text):
                self._add(cfg_map, ck, mod_id)

            note_tokens = tokenize(full_note_text, expand_synonyms=False)
            for tok in set(note_tokens):
                kw_map.setdefault(tok, {})[mod_id] = max(kw_map.get(tok, {}).get(mod_id, 0.0), 0.85)
            for bg in set(extract_bigrams(note_tokens)):
                kw_map.setdefault(bg, {})[mod_id] = max(kw_map.get(bg, {}).get(mod_id, 0.0), 1.15)

        self.error_codes = {k: sorted(v) for k, v in sorted(err_map.items())}
        self.error_code_prefixes = {k: sorted(v) for k, v in sorted(pref_map.items())}
        self.erp_versions = {k: sorted(v) for k, v in sorted(ver_map.items())}
        self.config_keys = {k: sorted(v) for k, v in sorted(cfg_map.items())}
        self.modules = {
            m: {
                "module_note_id": f"MOD-{m.upper()}" if m != "other" else None,
                "inferred_ticket_ids": sorted(inferred_by_mod[m]),
                "reported_ticket_ids": sorted(reported_by_mod[m]),
            }
            for m in ALL_MODULES
        }
        self.keywords = {
            kw: [[sid, round(weight, 4)] for sid, weight in sorted(sources.items())]
            for kw, sources in sorted(kw_map.items())
        }

    def query(self, ticket_text: str, reported_module: Optional[str] = None) -> Dict[str, Any]:
        codes = extract_error_codes(ticket_text)
        versions = extract_erp_versions(ticket_text)
        hotfixes = extract_hotfixes(ticket_text)
        config_keys = extract_config_keys(ticket_text)
        q_tokens = tokenize(ticket_text, expand_synonyms=True)
        q_bigrams = extract_bigrams(q_tokens)
        norm_mod_hint = normalize_module_hint(reported_module)

        scores: Dict[str, float] = {}
        matched_attrs: Dict[str, Dict[str, List[str]]] = {}
        exact_error_code_hits: Set[str] = set()
        module_votes: Dict[str, float] = {m: 0.0 for m in ALL_MODULES}

        def record(sid: str, bucket: str, value: str, delta: float) -> None:
            scores[sid] = scores.get(sid, 0.0) + delta
            lst = matched_attrs.setdefault(sid, {}).setdefault(bucket, [])
            if value not in lst:
                lst.append(value)

        for code in codes:
            mod_from_code = error_code_prefix_to_module(code)
            if mod_from_code:
                module_votes[mod_from_code] += 2.0
            for sid in self.error_codes.get(code, ()):
                exact_error_code_hits.add(sid)
                record(sid, "error_codes", code, 1.0)
            pref = error_code_prefix(code)
            for sid in self.error_code_prefixes.get(pref, ()):
                if sid not in exact_error_code_hits:
                    record(sid, "error_code_prefixes", pref, 0.25)

        for ck in config_keys:
            for sid in self.config_keys.get(ck, ()):
                record(sid, "config_keys", ck, 0.50)

        for ver in versions + hotfixes:
            for sid in self.erp_versions.get(ver, ()):
                record(sid, "erp_versions", ver, 0.20)

        kw_raw: Dict[str, float] = {}
        kw_hits: Dict[str, List[str]] = {}
        for term in set(q_tokens) | set(q_bigrams):
            postings = self.keywords.get(term)
            if not postings:
                continue
            idf_factor = 1.0 if len(postings) <= 8 else (0.6 if len(postings) <= 18 else 0.25)
            term_boost = 1.4 if "_" in term else 1.0
            for sid, weight in postings:
                kw_raw[sid] = kw_raw.get(sid, 0.0) + float(weight) * idf_factor * term_boost
                kw_hits.setdefault(sid, []).append(term)
        if kw_raw:
            max_kw = max(kw_raw.values())
            for sid, val in kw_raw.items():
                scores[sid] = scores.get(sid, 0.0) + 0.30 * min(1.0, val / max(max_kw, 3.0))
                matched_attrs.setdefault(sid, {})["keywords"] = sorted(kw_hits[sid])[:10]

        if norm_mod_hint and norm_mod_hint in self.modules:
            module_votes[norm_mod_hint] += 0.25
            mod_info = self.modules[norm_mod_hint]
            if mod_info.get("module_note_id"):
                record(mod_info["module_note_id"], "module_hint", norm_mod_hint, 0.05)
            for sid in mod_info.get("inferred_ticket_ids", ()):
                if sid in scores:
                    record(sid, "module_hint", norm_mod_hint, 0.05)

        return {
            "scores": {sid: round(min(1.0, val), 6) for sid, val in sorted(scores.items())},
            "exact_error_code_hits": sorted(exact_error_code_hits),
            "matched_attributes": {k: matched_attrs[k] for k in sorted(matched_attrs)},
            "extracted": {
                "error_codes": codes,
                "erp_versions": versions,
                "hotfixes": hotfixes,
                "config_keys": config_keys,
                "reported_module_normalized": norm_mod_hint,
            },
            "module_votes": {k: round(v, 4) for k, v in module_votes.items()},
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "error_codes": self.error_codes,
            "error_code_prefixes": self.error_code_prefixes,
            "erp_versions": self.erp_versions,
            "config_keys": self.config_keys,
            "modules": self.modules,
            "keywords": self.keywords,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AttributeIndex":
        idx = cls()
        idx.error_codes = {k: list(v) for k, v in data.get("error_codes", {}).items()}
        idx.error_code_prefixes = {k: list(v) for k, v in data.get("error_code_prefixes", {}).items()}
        idx.erp_versions = {k: list(v) for k, v in data.get("erp_versions", {}).items()}
        idx.config_keys = {k: list(v) for k, v in data.get("config_keys", {}).items()}
        idx.modules = dict(data.get("modules", {}))
        idx.keywords = dict(data.get("keywords", {}))
        return idx


@dataclass
class LoadedIndex:
    """In-memory handle over persisted kb_index.json."""

    documents: Dict[str, Dict[str, Any]]
    inferred_modules: Dict[str, str]
    tree: "HierarchicalKnowledgeTree"
    attributes: AttributeIndex
    bm25: BM25Index
    valid_source_ids: frozenset[str]
    metadata: Dict[str, Any]


def _parse_module_note(module_name: str, text: str) -> Dict[str, Any]:
    normalized = text.replace("\r\n", "\n").strip()
    overview_lines: List[str] = []
    bullets: List[str] = []
    for line in normalized.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("- "):
            bullets.append(stripped[2:].strip())
        elif not re.match(r"^(?:problems|common calls|usual small fixes).*:?\s*$", stripped, re.I):
            overview_lines.append(stripped)
    return {
        "source_id": f"MOD-{module_name.upper()}",
        "source_type": "module_note",
        "module": module_name,
        "full_text": normalized,
        "overview_text": "\n".join(overview_lines).strip(),
        "bullets": bullets,
    }


def _load_module_notes(modules_dir: Path) -> Dict[str, Dict[str, Any]]:
    if not modules_dir.is_dir():
        raise FileNotFoundError(f"Module notes directory not found: {modules_dir}")
    notes: Dict[str, Dict[str, Any]] = {}
    for txt_path in sorted(modules_dir.glob("*.txt")):
        note = _parse_module_note(txt_path.stem.strip().lower(), txt_path.read_text(encoding="utf-8"))
        notes[note["source_id"]] = note
    return notes


def _build_bm25_docs(
    tickets: List[Dict[str, Any]],
    module_notes: Dict[str, Dict[str, Any]],
) -> List[BM25Document]:
    docs: List[BM25Document] = []
    for ticket in sorted(tickets, key=lambda t: t["ticket_id"]):
        tid = ticket["ticket_id"]
        subject = str(ticket.get("subject") or "")
        desc = str(ticket.get("description") or "")
        att = str(ticket.get("attachments_text") or "")
        docs.append(
            BM25Document(
                doc_key=f"ticket:{tid}",
                source_id=tid,
                source_type="ticket",
                text_snippet=f"{subject}: {desc}"[:240],
                field_tokens={
                    "error_codes": tokenize(" ".join(ticket.get("error_codes") or []), expand_synonyms=False),
                    "subject": tokenize(subject, expand_synonyms=True),
                    "description": tokenize(f"{desc} {att}".strip(), expand_synonyms=True),
                    "root_cause": tokenize(str(ticket.get("root_cause") or ""), expand_synonyms=True),
                    "solution": tokenize(str(ticket.get("solution") or ""), expand_synonyms=True),
                    "steps": tokenize(" ".join(str(s) for s in (ticket.get("resolution_steps") or [])), expand_synonyms=True),
                },
            )
        )

    for mod_id, note in sorted(module_notes.items()):
        overview = str(note.get("overview_text") or "")
        if overview:
            docs.append(
                BM25Document(
                    doc_key=f"module:{mod_id}:overview",
                    source_id=mod_id,
                    source_type="module_note",
                    text_snippet=overview[:240].replace("\n", " "),
                    field_tokens={
                        "note_body": tokenize(overview, expand_synonyms=True),
                        "error_codes": tokenize(" ".join(extract_error_codes(overview)), expand_synonyms=False),
                    },
                )
            )
        for idx, bullet in enumerate(note.get("bullets") or [], start=1):
            docs.append(
                BM25Document(
                    doc_key=f"module:{mod_id}:bullet:{idx}",
                    source_id=mod_id,
                    source_type="module_note",
                    text_snippet=bullet[:240],
                    field_tokens={
                        "note_bullet": tokenize(bullet, expand_synonyms=True),
                        "error_codes": tokenize(" ".join(extract_error_codes(bullet)), expand_synonyms=False),
                    },
                )
            )
    return docs


def build_index(tickets_path: Path, modules_dir: Path, index_dir: Path) -> Path:
    """Build byte-identical kb_index.json from past tickets and module notes."""
    from .retrieval import HierarchicalKnowledgeTree

    resolved_tickets = Path(tickets_path)
    if resolved_tickets.name.lower() == "practice_tickets.json":
        raise ValueError(
            "Refusing to index practice_tickets.json! "
            "Practice tickets are strictly for evaluation, never the knowledge base."
        )
    if not resolved_tickets.is_file():
        raise FileNotFoundError(f"Tickets file not found: {resolved_tickets}")

    raw_tickets: List[Dict[str, Any]] = json.loads(resolved_tickets.read_text(encoding="utf-8"))
    if not isinstance(raw_tickets, list):
        raise ValueError(f"Expected a JSON list of tickets in {resolved_tickets}")
    if raw_tickets and isinstance(raw_tickets[0], dict) and "gold" in raw_tickets[0]:
        raise ValueError(f"Refusing to index evaluation file {resolved_tickets} (contains 'gold' labels).")

    tickets = sorted(raw_tickets, key=lambda t: str(t["ticket_id"]))
    module_notes = _load_module_notes(Path(modules_dir))

    tree = HierarchicalKnowledgeTree()
    inferred_modules = tree.build(tickets=tickets, module_notes=module_notes)

    attributes = AttributeIndex()
    attributes.build(tickets=tickets, inferred_modules=inferred_modules, module_notes=module_notes)

    bm25 = BM25Index()
    bm25.build(_build_bm25_docs(tickets=tickets, module_notes=module_notes))

    documents: Dict[str, Dict[str, Any]] = {t["ticket_id"]: t for t in tickets}
    documents.update(module_notes)

    payload: Dict[str, Any] = {
        "schema_version": INDEX_SCHEMA_VERSION,
        "metadata": {
            "n_tickets": len(tickets),
            "n_module_notes": len(module_notes),
            "n_bm25_docs": bm25.doc_count,
            "n_error_codes": len(attributes.error_codes),
            "n_erp_versions": len(attributes.erp_versions),
            "n_config_keys": len(attributes.config_keys),
            "n_keywords": len(attributes.keywords),
            "source_tickets_file": resolved_tickets.name,
        },
        "inferred_modules": dict(sorted(inferred_modules.items())),
        "documents": dict(sorted(documents.items())),
        "knowledge_tree": tree.to_dict(),
        "attribute_index": attributes.to_dict(),
        "bm25_index": bm25.to_dict(),
    }

    out_dir = Path(index_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = out_dir / INDEX_FILENAME
    index_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return index_path


def load_index(index_dir: Path) -> LoadedIndex:
    """Load persisted kb_index.json once into memory."""
    from .retrieval import HierarchicalKnowledgeTree

    index_path = Path(index_dir) / INDEX_FILENAME
    if not index_path.is_file():
        raise FileNotFoundError(
            f"Persisted index not found at {index_path}. "
            f"Run: python -m solution index --tickets data/tickets/past_tickets.json"
        )
    data = json.loads(index_path.read_text(encoding="utf-8"))
    documents: Dict[str, Dict[str, Any]] = data["documents"]
    return LoadedIndex(
        documents=documents,
        inferred_modules=dict(data.get("inferred_modules", {})),
        tree=HierarchicalKnowledgeTree.from_dict(data["knowledge_tree"]),
        attributes=AttributeIndex.from_dict(data["attribute_index"]),
        bm25=BM25Index.from_dict(data["bm25_index"]),
        valid_source_ids=frozenset(documents.keys()),
        metadata=dict(data.get("metadata", {})),
    )
