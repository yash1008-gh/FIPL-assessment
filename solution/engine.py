"""End-to-end prediction pipeline and exact validation/VALIDATION.md evaluator."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .config import Settings
from .indexes import LoadedIndex, load_index
from .llm import BaseLLMClient, build_llm_client, build_prompts
from .retrieval import HybridRetriever
from .safety import apply_guardrails, build_fallback_prediction
from .schemas import MetricsReport, MetricsValues, Prediction, Telemetry, TicketInput


class TicketAssistant:
    """Loads persisted kb_index.json once and runs hybrid retrieval + 1 LLM call per ticket."""

    def __init__(
        self,
        settings: Settings,
        llm_client: Optional[BaseLLMClient] = None,
        loaded_index: Optional[LoadedIndex] = None,
    ) -> None:
        self.settings = settings
        self.index: LoadedIndex = loaded_index or load_index(settings.index_dir)
        self.retriever = HybridRetriever(self.index)
        self._owns_llm = llm_client is None
        self.llm: BaseLLMClient = llm_client or build_llm_client(settings)

    def close(self) -> None:
        if self._owns_llm:
            self.llm.close()

    def __enter__(self) -> "TicketAssistant":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def predict_one(self, ticket: TicketInput) -> Prediction:
        t0 = time.perf_counter()
        try:
            retrieval = self.retriever.retrieve(ticket, top_k=self.settings.top_k)
            system_prompt, user_prompt = build_prompts(ticket, retrieval)
            elapsed_s = time.perf_counter() - t0
            call_timeout = min(
                self.settings.timeout_seconds,
                max(1.0, self.settings.ticket_budget_seconds - elapsed_s),
            )
            llm_resp = self.llm.complete_json(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                timeout_seconds=call_timeout,
            )
            telemetry = Telemetry(
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                input_tokens=int(llm_resp.input_tokens),
                output_tokens=int(llm_resp.output_tokens),
                cost_usd=round(float(llm_resp.cost_usd), 6),
                model=llm_resp.model,
            )
            return apply_guardrails(
                raw_llm_output=llm_resp.parsed_json,
                ticket=ticket,
                retrieval=retrieval,
                valid_kb_ids=self.index.valid_source_ids,
                telemetry=telemetry,
                llm_provider=llm_resp.provider,
                used_fallback=llm_resp.used_fallback,
            )
        except Exception as exc:
            return build_fallback_prediction(
                ticket=ticket,
                error_msg=str(exc),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                model=self.settings.gemini_model if self.settings.gemini_api_key else self.settings.groq_model,
            )

    def predict_batch(self, tickets: List[TicketInput], pace_seconds: float = 0.0) -> List[Prediction]:
        """Run predictions sequentially; optional inter-ticket pacing is NOT counted in latency_ms."""
        results: List[Prediction] = []
        for idx, ticket in enumerate(tickets):
            results.append(self.predict_one(ticket))
            if pace_seconds > 0.0 and idx + 1 < len(tickets):
                time.sleep(pace_seconds)
        return results

    def predict_jsonl(self, input_path: Path, output_path: Path, pace_seconds: float = 0.0) -> int:
        in_path, out_path = Path(input_path), Path(output_path)
        if not in_path.is_file():
            raise FileNotFoundError(f"Input JSONL file not found: {in_path}")
        raw_lines = [line.strip() for line in in_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fout:
            for idx, stripped in enumerate(raw_lines):
                raw_obj = json.loads(stripped)
                try:
                    ticket = TicketInput.model_validate(raw_obj)
                    prediction = self.predict_one(ticket)
                except Exception as exc:
                    fallback_id = str(raw_obj.get("ticket_id") or f"LINE-{idx + 1}")
                    fallback_ticket = TicketInput(
                        ticket_id=fallback_id if fallback_id.startswith("T-") else "T-0000",
                        created_at=str(raw_obj.get("created_at") or "1970-01-01T00:00:00Z"),
                        client_id=str(raw_obj.get("client_id") or "C-000"),
                        subject=str(raw_obj.get("subject") or ""),
                        description=str(raw_obj.get("description") or ""),
                    )
                    prediction = build_fallback_prediction(
                        ticket=fallback_ticket,
                        error_msg=f"Invalid input record on line {idx + 1}: {exc}",
                        latency_ms=0.0,
                        model=self.settings.gemini_model,
                    )
                    prediction.ticket_id = fallback_id
                fout.write(json.dumps(prediction.model_dump(), ensure_ascii=False) + "\n")
                if pace_seconds > 0.0 and idx + 1 < len(raw_lines):
                    time.sleep(pace_seconds)
        return len(raw_lines)


def compute_f1(pairs: List[Tuple[bool, bool]]) -> float:
    """Binary F1 over (gold_positive, pred_positive) with VALIDATION.md special cases."""
    tp = sum(1 for g, p in pairs if g and p)
    fp = sum(1 for g, p in pairs if (not g) and p)
    fn = sum(1 for g, p in pairs if g and (not p))
    if tp == 0 and fp == 0 and fn == 0:
        return 1.0
    if tp == 0:
        return 0.0
    denom = (2 * tp) + fp + fn
    return (2.0 * tp) / denom if denom > 0 else 0.0


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))]


def compute_metrics(
    gold_items: List[Dict[str, Any]],
    predictions: List[Prediction],
) -> Tuple[MetricsValues, Dict[str, Any]]:
    if len(gold_items) != len(predictions):
        raise ValueError(f"Mismatch between gold ({len(gold_items)}) and predictions ({len(predictions)})")
    n = len(gold_items)
    if n == 0:
        raise ValueError("Cannot evaluate on an empty dataset.")

    solv_hits = citation_eligible = citation_hits = module_hits = 0
    clarity_pairs: List[Tuple[bool, bool]] = []
    tech_pairs: List[Tuple[bool, bool]] = []
    total_cost = 0.0
    latencies_ms: List[float] = []
    fallback_count = 0

    for item, pred in zip(gold_items, predictions):
        gold = item["gold"]
        if bool(pred.solvable_by_ai.value) == bool(gold["solvable_by_ai"]):
            solv_hits += 1
        clarity_pairs.append((not bool(gold["is_clear"]), not bool(pred.clarity.is_clear)))
        tech_pairs.append((bool(gold["requires_technical_team"]), bool(pred.requires_technical_team)))
        gold_sources = set(gold.get("relevant_source_ids") or [])
        if gold_sources:
            citation_eligible += 1
            if {c.id for c in pred.citations} & gold_sources:
                citation_hits += 1
        total_cost += float(pred.telemetry.cost_usd)
        latencies_ms.append(float(pred.telemetry.latency_ms))
        if pred.classification.module == gold.get("module"):
            module_hits += 1
        if (pred.debug or {}).get("used_fallback"):
            fallback_count += 1

    metrics = MetricsValues(
        solvability_accuracy=round(solv_hits / n, 4),
        clarity_f1=round(compute_f1(clarity_pairs), 4),
        technical_routing_f1=round(compute_f1(tech_pairs), 4),
        citation_hit_rate=round(citation_hits / citation_eligible, 4) if citation_eligible else 0.0,
        avg_cost_usd_per_ticket=round(total_cost / n, 4),
    )
    diagnostics = {
        "n_tickets": n,
        "citation_eligible_tickets": citation_eligible,
        "module_accuracy": round(module_hits / n, 4),
        "groq_fallbacks_used": fallback_count,
        "p50_latency_ms": round(_percentile(latencies_ms, 50), 2),
        "p95_latency_ms": round(_percentile(latencies_ms, 95), 2),
        "max_latency_ms": round(max(latencies_ms), 2),
        "pct_within_15s": round((sum(1 for ms in latencies_ms if ms <= 15_000.0) / n) * 100.0, 2),
    }
    return metrics, diagnostics


def evaluate_dataset(
    gold_path: Path,
    out_path: Path,
    settings: Settings,
    llm_client: Optional[BaseLLMClient] = None,
    predictions_out: Optional[Path] = None,
    pace_seconds: float = 0.0,
) -> Tuple[MetricsReport, Dict[str, Any]]:
    gpath = Path(gold_path)
    if not gpath.is_file():
        raise FileNotFoundError(f"Gold evaluation file not found: {gpath}")
    gold_items: List[Dict[str, Any]] = json.loads(gpath.read_text(encoding="utf-8"))
    tickets = [TicketInput.model_validate(item["input"]) for item in gold_items]

    with TicketAssistant(settings=settings, llm_client=llm_client) as assistant:
        predictions = assistant.predict_batch(tickets, pace_seconds=pace_seconds)

    if predictions_out is not None:
        pout = Path(predictions_out)
        pout.parent.mkdir(parents=True, exist_ok=True)
        with pout.open("w", encoding="utf-8") as f:
            for pred in predictions:
                f.write(json.dumps(pred.model_dump(), ensure_ascii=False) + "\n")

    metrics, diagnostics = compute_metrics(gold_items, predictions)
    report = MetricsReport(
        schema_version="1.0",
        candidate_name=settings.candidate_name,
        dataset=gpath.name,
        n_tickets=len(gold_items),
        metrics=metrics,
    )
    opath = Path(out_path)
    opath.parent.mkdir(parents=True, exist_ok=True)
    opath.write_text(json.dumps(report.model_dump(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report, diagnostics
