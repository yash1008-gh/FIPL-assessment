"""Tests for deterministic indexing, 4-level tree, 5 attribute indexes, BM25, and hybrid retrieval."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from solution.indexes import build_index, load_index
from solution.retrieval import HybridRetriever
from solution.schemas import TicketInput
from solution.text_utils import extract_erp_versions, extract_error_codes

ROOT = Path(__file__).resolve().parents[2]
PAST_TICKETS = ROOT / "data" / "tickets" / "past_tickets.json"
PRACTICE_TICKETS = ROOT / "data" / "tickets" / "practice_tickets.json"
MODULES_DIR = ROOT / "data" / "modules"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_index_is_byte_identical_idempotent(tmp_path: Path) -> None:
    p1 = build_index(PAST_TICKETS, MODULES_DIR, tmp_path / "run1")
    p2 = build_index(PAST_TICKETS, MODULES_DIR, tmp_path / "run2")
    assert _sha256(p1) == _sha256(p2)


def test_index_refuses_practice_tickets(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="practice_tickets"):
        build_index(PRACTICE_TICKETS, MODULES_DIR, tmp_path / "bad_idx")


def test_index_preserves_originals_and_infers_mislabeled_modules(tmp_path: Path) -> None:
    build_index(PAST_TICKETS, MODULES_DIR, tmp_path)
    loaded = load_index(tmp_path)

    raw_past = json.loads(PAST_TICKETS.read_text(encoding="utf-8"))
    assert loaded.metadata["n_tickets"] == 60
    assert loaded.metadata["n_module_notes"] == 5

    for orig in raw_past:
        assert loaded.documents[orig["ticket_id"]] == orig

    assert loaded.inferred_modules["T-10015"] == "inventory"
    assert loaded.inferred_modules["T-10043"] == "sales"
    assert loaded.inferred_modules["T-10007"] == "hr_payroll"
    assert loaded.inferred_modules["T-10035"] == "inventory"
    assert loaded.inferred_modules["T-10047"] == "procurement"
    assert loaded.inferred_modules["T-10008"] == "other"


def test_attribute_indexes_and_version_noise_filtering(tmp_path: Path) -> None:
    build_index(PAST_TICKETS, MODULES_DIR, tmp_path)
    loaded = load_index(tmp_path)
    attrs = loaded.attributes

    assert "INV-VAL-900" in attrs.error_codes
    assert set(attrs.error_codes["SAL-EINV-401"]) == {"T-10004", "T-10017"}
    assert "9.2.6" in attrs.erp_versions
    assert "0.01" not in attrs.erp_versions
    assert "8.5" not in attrs.erp_versions
    assert len(attrs.config_keys) > 0
    assert set(attrs.modules.keys()) == {"finance", "inventory", "sales", "procurement", "hr_payroll", "other"}
    assert len(attrs.keywords) > 50

    assert extract_error_codes("Seen INV-VAL-900 on T-10002 with HF-9.2.6-031") == ["INV-VAL-900"]
    assert extract_erp_versions("Balance 0.01 and 8.5 cartons on version 9.2.6") == ["9.2.6"]


def test_shared_error_code_returns_both_developer_and_support_tickets(tmp_path: Path) -> None:
    build_index(PAST_TICKETS, MODULES_DIR, tmp_path)
    loaded = load_index(tmp_path)
    retriever = HybridRetriever(loaded)

    ticket = TicketInput(
        ticket_id="T-99001",
        created_at="2026-11-01T10:00:00Z",
        client_id="C-100",
        priority="P2",
        module="finance",
        subject="E-invoice fails",
        description="Getting SAL-EINV-401 when requesting government invoice number.",
    )
    res = retriever.retrieve(ticket, top_k=5)
    ids = [d.source_id for d in res.documents]
    assert 3 <= len(ids) <= 5
    assert len(ids) == len(set(ids))
    assert "T-10004" in ids and "T-10017" in ids
    assert all(d.exact_error_code_match for d in res.documents[:2])


def test_retrieval_hits_practice_gold_sources(tmp_path: Path) -> None:
    build_index(PAST_TICKETS, MODULES_DIR, tmp_path)
    loaded = load_index(tmp_path)
    retriever = HybridRetriever(loaded)

    practice = json.loads(PRACTICE_TICKETS.read_text(encoding="utf-8"))
    eligible = hits = 0
    for item in practice:
        gold_srcs = set(item["gold"].get("relevant_source_ids") or [])
        if not gold_srcs:
            continue
        eligible += 1
        res = retriever.retrieve(TicketInput.model_validate(item["input"]), top_k=5)
        if {d.source_id for d in res.documents} & gold_srcs:
            hits += 1

    assert eligible == 15
    assert (hits / eligible) >= 0.95, f"Offline retrieval hit@5 too low: {hits}/{eligible}"
