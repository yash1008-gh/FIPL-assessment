"""CLI exposing the four required commands: index, predict, evaluate, view."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from .config import DEFAULT_INDEX_DIR, DEFAULT_MODULES_DIR, ConfigurationError, load_settings
from .engine import TicketAssistant, evaluate_dataset
from .indexes import build_index
from .safety import VALID_ROLES, render_view


def _find_prediction(predictions_path: Path, ticket_id: str) -> dict:
    if not predictions_path.is_file():
        raise FileNotFoundError(f"Predictions file not found: {predictions_path}")
    for line in predictions_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            if record.get("ticket_id") == ticket_id:
                return record
    raise KeyError(f"Ticket {ticket_id!r} not found in {predictions_path}")


def _cmd_index(args: argparse.Namespace) -> int:
    settings = load_settings(index_dir=args.index_dir, modules_dir=args.modules_dir)
    index_path = build_index(args.tickets, settings.modules_dir, settings.index_dir)
    meta = json.loads(index_path.read_text(encoding="utf-8"))["metadata"]
    print(
        f"Indexed {meta['n_tickets']} tickets and {meta['n_module_notes']} module notes "
        f"into {index_path} "
        f"(error_codes={meta['n_error_codes']}, versions={meta['n_erp_versions']}, "
        f"config_keys={meta['n_config_keys']}, keywords={meta['n_keywords']}, "
        f"bm25_docs={meta['n_bm25_docs']})"
    )
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    settings = load_settings(index_dir=args.index_dir)
    with TicketAssistant(settings=settings) as assistant:
        count = assistant.predict_jsonl(args.input, args.output, pace_seconds=args.pace_seconds)
    print(f"Wrote {count} prediction(s) to {args.output}")
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    settings = load_settings(index_dir=args.index_dir, candidate_name=args.candidate_name)
    report, diag = evaluate_dataset(
        gold_path=args.gold,
        out_path=args.out,
        settings=settings,
        predictions_out=args.predictions_out,
        pace_seconds=args.pace_seconds,
    )
    print(f"Wrote metrics to {args.out}")
    print(json.dumps(report.model_dump(), indent=2))
    print(
        f"Diagnostics: module_accuracy={diag['module_accuracy']}, "
        f"groq_fallbacks={diag['groq_fallbacks_used']}, "
        f"p50={diag['p50_latency_ms']}ms, p95={diag['p95_latency_ms']}ms, "
        f"max={diag['max_latency_ms']}ms, within_15s={diag['pct_within_15s']}%"
    )
    return 0


def _cmd_view(args: argparse.Namespace) -> int:
    pred = _find_prediction(args.predictions, args.ticket_id)
    print(json.dumps(render_view(pred, args.role, args.user, args.assigned_to), indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m solution",
        description="Hybrid Vectorless RAG ERP Support Ticket Assistant",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="Build deterministic persisted KB indexes")
    p_index.add_argument("--tickets", type=Path, required=True, help="Path to past_tickets.json")
    p_index.add_argument("--modules-dir", type=Path, default=DEFAULT_MODULES_DIR)
    p_index.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    p_index.set_defaults(func=_cmd_index)

    p_pred = sub.add_parser("predict", help="Predict on a JSONL file of tickets")
    p_pred.add_argument("--input", type=Path, required=True)
    p_pred.add_argument("--output", type=Path, required=True)
    p_pred.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    p_pred.add_argument("--pace-seconds", type=float, default=0.0, help="Optional delay between requests (not counted in latency_ms)")
    p_pred.set_defaults(func=_cmd_predict)

    p_eval = sub.add_parser("evaluate", help="Evaluate on a gold dataset and write metrics.json")
    p_eval.add_argument("--gold", type=Path, required=True)
    p_eval.add_argument("--out", type=Path, required=True)
    p_eval.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    p_eval.add_argument("--candidate-name", type=str, default=None)
    p_eval.add_argument("--predictions-out", type=Path, default=None)
    p_eval.add_argument("--pace-seconds", type=float, default=0.0, help="Optional delay between requests (not counted in latency_ms)")
    p_eval.set_defaults(func=_cmd_evaluate)

    p_view = sub.add_parser("view", help="Display one ticket filtered by viewer RBAC role")
    p_view.add_argument("--predictions", type=Path, required=True)
    p_view.add_argument("--ticket-id", type=str, required=True)
    p_view.add_argument("--role", type=str, required=True, choices=VALID_ROLES)
    p_view.add_argument("--user", type=str, default=None)
    p_view.add_argument("--assigned-to", type=str, default=None)
    p_view.set_defaults(func=_cmd_view)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (ConfigurationError, FileNotFoundError, KeyError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
