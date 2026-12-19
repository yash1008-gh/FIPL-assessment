"""Unit tests for evaluator F1/metrics and end-to-end subprocess CLI tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from solution.engine import compute_f1, compute_metrics
from solution.schemas import (
    Citation,
    Clarity,
    Classification,
    Prediction,
    Solution,
    SolvableByAI,
    Telemetry,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "validation"))
from validate_submission import validate as schema_validate  # noqa: E402

METRICS_SCHEMA = json.loads((ROOT / "data" / "schema" / "metrics.schema.json").read_text(encoding="utf-8"))
PRED_SCHEMA = json.loads((ROOT / "data" / "schema" / "prediction.schema.json").read_text(encoding="utf-8"))
PAST_TICKETS = ROOT / "data" / "tickets" / "past_tickets.json"
PRACTICE_TICKETS = ROOT / "data" / "tickets" / "practice_tickets.json"


def test_f1_special_cases() -> None:
    assert compute_f1([(False, False), (False, False)]) == 1.0
    assert compute_f1([(True, False), (False, False)]) == 0.0
    assert compute_f1([(False, True), (False, False)]) == 0.0
    assert round(compute_f1([(True, True), (True, False), (False, True)]), 4) == 0.5


def test_compute_metrics_exact_definitions_and_rounding() -> None:
    gold = [
        {"input": {"ticket_id": "T-1"}, "gold": {"solvable_by_ai": True, "is_clear": False, "module": "finance", "requires_technical_team": True, "relevant_source_ids": ["T-10001", "MOD-FINANCE"]}},
        {"input": {"ticket_id": "T-2"}, "gold": {"solvable_by_ai": False, "is_clear": True, "module": "other", "requires_technical_team": False, "relevant_source_ids": []}},
    ]
    preds = [
        Prediction(
            ticket_id="T-1", solvable_by_ai=SolvableByAI(value=True, confidence=0.9, reason="ok"),
            clarity=Clarity(is_clear=False, missing_information=["id"], suggested_rewrite="x"),
            classification=Classification(module="finance"), requires_technical_team=True,
            visibility="technical_restricted", solution=Solution(summary="Escalated", steps=["Wait"], audience="client"),
            citations=[Citation(source_type="module_note", id="MOD-FINANCE", relevance=0.9)],
            confidence=0.8, telemetry=Telemetry(latency_ms=100.0, input_tokens=10, output_tokens=5, cost_usd=0.002, model="m"),
        ),
        Prediction(
            ticket_id="T-2", solvable_by_ai=SolvableByAI(value=True, confidence=0.5, reason="wrong"),
            clarity=Clarity(is_clear=True, missing_information=[], suggested_rewrite=None),
            classification=Classification(module="other"), requires_technical_team=False,
            visibility="direct", solution=Solution(summary="s", steps=[], audience="client"),
            citations=[], confidence=0.3, telemetry=Telemetry(latency_ms=200.0, input_tokens=10, output_tokens=5, cost_usd=0.004, model="m"),
        ),
    ]
    metrics, _ = compute_metrics(gold, preds)
    assert metrics.solvability_accuracy == 0.5
    assert metrics.clarity_f1 == 1.0
    assert metrics.technical_routing_f1 == 1.0
    assert metrics.citation_hit_rate == 1.0
    assert metrics.avg_cost_usd_per_ticket == 0.003


def test_end_to_end_cli_four_commands(tmp_path: Path) -> None:
    env = os.environ.copy()
    env["USE_MOCK_LLM"] = "1"
    idx_dir, in_jsonl, out_jsonl, metrics_json = tmp_path / "idx", tmp_path / "in.jsonl", tmp_path / "preds.jsonl", tmp_path / "metrics.json"
    practice = json.loads(PRACTICE_TICKETS.read_text(encoding="utf-8"))
    in_jsonl.write_text("\n".join(json.dumps(x["input"]) for x in practice) + "\n", encoding="utf-8")

    r_idx = subprocess.run(
        [sys.executable, "-m", "solution", "index", "--tickets", str(PAST_TICKETS), "--index-dir", str(idx_dir)],
        cwd=str(ROOT), env=env, capture_output=True, text=True, check=True,
    )
    assert "Indexed 60 tickets" in r_idx.stdout

    subprocess.run(
        [sys.executable, "-m", "solution", "predict", "--input", str(in_jsonl), "--output", str(out_jsonl), "--index-dir", str(idx_dir)],
        cwd=str(ROOT), env=env, capture_output=True, text=True, check=True,
    )
    pred_lines = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(pred_lines) == len(practice)
    for rec in pred_lines:
        assert schema_validate(rec, PRED_SCHEMA) == []

    subprocess.run(
        [sys.executable, "-m", "solution", "evaluate", "--gold", str(PRACTICE_TICKETS), "--out", str(metrics_json), "--index-dir", str(idx_dir), "--candidate-name", "Smoke Test"],
        cwd=str(ROOT), env=env, capture_output=True, text=True, check=True,
    )
    mj = json.loads(metrics_json.read_text(encoding="utf-8"))
    assert schema_validate(mj, METRICS_SCHEMA) == []
    assert all(round(v, 4) == v for v in mj["metrics"].values())

    tech_tid = next(p["ticket_id"] for p in pred_lines if p["requires_technical_team"])
    r_client = subprocess.run(
        [sys.executable, "-m", "solution", "view", "--predictions", str(out_jsonl), "--ticket-id", tech_tid, "--role", "client"],
        cwd=str(ROOT), env=env, capture_output=True, text=True, check=True,
    )
    assert "technical_solution" not in json.loads(r_client.stdout)

    r_dev = subprocess.run(
        [sys.executable, "-m", "solution", "view", "--predictions", str(out_jsonl), "--ticket-id", tech_tid, "--role", "developer", "--user", "dev_17", "--assigned-to", "dev_17"],
        cwd=str(ROOT), env=env, capture_output=True, text=True, check=True,
    )
    assert json.loads(r_dev.stdout)["access_granted_to_technical_fix"] is True
