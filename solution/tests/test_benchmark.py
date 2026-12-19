"""Latency and scalability benchmark tests (retrieval overhead vs 15s SLA)."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

from solution.indexes import build_index, load_index
from solution.retrieval import HybridRetriever
from solution.schemas import TicketInput

ROOT = Path(__file__).resolve().parents[2]
PAST_TICKETS = ROOT / "data" / "tickets" / "past_tickets.json"
PRACTICE_TICKETS = ROOT / "data" / "tickets" / "practice_tickets.json"
MODULES_DIR = ROOT / "data" / "modules"


def _p95(values: list[float]) -> float:
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1))
    return ordered[idx]


def test_retrieval_latency_on_practice_tickets(tmp_path: Path) -> None:
    t0 = time.perf_counter()
    build_index(PAST_TICKETS, MODULES_DIR, tmp_path)
    build_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    loaded = load_index(tmp_path)
    load_ms = (time.perf_counter() - t1) * 1000.0

    retriever = HybridRetriever(loaded)
    practice = json.loads(PRACTICE_TICKETS.read_text(encoding="utf-8"))
    latencies = []
    for item in practice:
        ticket = TicketInput.model_validate(item["input"])
        res = retriever.retrieve(ticket, top_k=5)
        latencies.append(res.retrieval_latency_ms)

    assert build_ms < 2000.0
    assert load_ms < 1000.0
    assert _p95(latencies) < 50.0, f"Retrieval p95 too slow: {_p95(latencies):.2f}ms"


def test_scalability_500_synthetic_tickets(tmp_path: Path) -> None:
    raw_past = json.loads(PAST_TICKETS.read_text(encoding="utf-8"))
    expanded = []
    counter = 10000
    while len(expanded) < 500:
        for base in raw_past:
            if len(expanded) >= 500:
                break
            counter += 1
            copy = dict(base)
            copy["ticket_id"] = f"T-{counter}"
            expanded.append(copy)

    big_file = tmp_path / "past_500.json"
    big_file.write_text(json.dumps(expanded), encoding="utf-8")

    idx_dir = tmp_path / "idx_500"
    build_index(big_file, MODULES_DIR, idx_dir)
    loaded = load_index(idx_dir)
    retriever = HybridRetriever(loaded)

    practice = json.loads(PRACTICE_TICKETS.read_text(encoding="utf-8"))
    latencies = [
        retriever.retrieve(TicketInput.model_validate(item["input"]), top_k=5).retrieval_latency_ms
        for item in practice
    ]
    assert _p95(latencies) < 100.0, f"500-ticket retrieval p95 too slow: {_p95(latencies):.2f}ms"
