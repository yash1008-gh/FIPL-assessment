"""Deterministic post-LLM guardrails (R2/R3/R5/R7) and pure-Python RBAC (`view`)."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set, Tuple

from .retrieval import RetrievalResult, RetrievedDocument
from .schemas import (
    Citation,
    Clarity,
    Classification,
    Prediction,
    Solution,
    SolvableByAI,
    TechnicalSolution,
    Telemetry,
    TicketInput,
)
from .text_utils import detect_technical_leakage

VALID_MODULES: Set[str] = {"finance", "inventory", "sales", "procurement", "hr_payroll", "other"}
VALID_AUDIENCES: Set[str] = {"client", "functional", "support", "developer"}
VALID_ROLES: Tuple[str, ...] = ("client", "support", "functional", "developer")

SAFE_ESCALATION_SUMMARY = "This issue has been escalated to the technical team for investigation."
SAFE_ESCALATION_STEP = "Wait for the technical team to confirm the fix before retrying the operation."
NO_EVIDENCE_NOTE = (
    "Note: No directly matching solution was found in the available knowledge base; "
    "please verify with support before acting."
)


def _clamp(val: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(val)))


def _safe_float(val: Any, default: float = 0.5) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _scrub_solution(solution: Solution) -> Tuple[Solution, List[str]]:
    """Deterministically remove developer-only tokens from public `solution`."""
    leaks: List[str] = []
    summary = solution.summary
    summary_leaks = detect_technical_leakage(summary)
    if summary_leaks:
        leaks.extend(summary_leaks)
        summary = SAFE_ESCALATION_SUMMARY

    steps: List[str] = []
    for step in solution.steps:
        step_leaks = detect_technical_leakage(step)
        if step_leaks:
            leaks.extend(step_leaks)
            if SAFE_ESCALATION_STEP not in steps:
                steps.append(SAFE_ESCALATION_STEP)
        else:
            steps.append(step)

    if not steps and leaks:
        steps = [SAFE_ESCALATION_STEP]
    return Solution(summary=summary, steps=steps, audience=solution.audience), leaks


def _doc_grounding_text(doc: RetrievedDocument) -> str:
    raw = doc.raw_document
    if doc.source_type == "module_note":
        return str(raw.get("full_text") or "")
    return "\n".join(
        [
            str(raw.get("subject") or ""),
            str(raw.get("description") or ""),
            str(raw.get("root_cause") or ""),
            str(raw.get("solution") or ""),
            " ".join(str(s) for s in (raw.get("resolution_steps") or [])),
            " ".join(str(c) for c in (raw.get("error_codes") or [])),
        ]
    )


def _is_quote_grounded(quote: str, doc: RetrievedDocument) -> bool:
    """Return True if quote appears verbatim or shares >=50% content tokens (>=4 chars)."""
    norm_q = re.sub(r"\s+", " ", quote.lower()).strip()
    norm_src = re.sub(r"\s+", " ", _doc_grounding_text(doc).lower())
    if not norm_q:
        return False
    if norm_q in norm_src:
        return True
    q_tokens = set(re.findall(r"[a-z0-9_-]{4,}", norm_q))
    if not q_tokens:
        return False
    src_tokens = set(re.findall(r"[a-z0-9_-]{4,}", norm_src))
    return (len(q_tokens & src_tokens) / len(q_tokens)) >= 0.50


def apply_guardrails(
    raw_llm_output: Dict[str, Any],
    ticket: TicketInput,
    retrieval: RetrievalResult,
    valid_kb_ids: Set[str] | frozenset[str],
    telemetry: Telemetry,
    llm_provider: str = "",
    used_fallback: bool = False,
) -> Prediction:
    """Validate, sanitize, calibrate, and convert raw LLM JSON into a strict Prediction."""
    retrieved_by_id: Dict[str, RetrievedDocument] = {d.source_id: d for d in retrieval.documents}
    retrieved_ids: Set[str] = set(retrieved_by_id.keys()) & set(valid_kb_ids)

    # R1: solvable_by_ai
    raw_solv = raw_llm_output.get("solvable_by_ai") or {}
    solv_reason = str(raw_solv.get("reason") or "Evaluated against ERP support scope.").strip()
    if len(solv_reason) > 400:
        solv_reason = solv_reason[:397] + "..."
    solvable = SolvableByAI(
        value=bool(raw_solv.get("value", True)),
        confidence=round(_clamp(_safe_float(raw_solv.get("confidence"), 0.5)), 4),
        reason=solv_reason,
    )

    # R2: clarity
    raw_clarity = raw_llm_output.get("clarity") or {}
    is_clear = bool(raw_clarity.get("is_clear", True))
    if is_clear:
        clarity = Clarity(is_clear=True, missing_information=[], suggested_rewrite=None)
    else:
        missing = [str(m).strip() for m in (raw_clarity.get("missing_information") or []) if str(m).strip()]
        if not missing:
            missing = ["affected document/record number", "exact error message or symptom"]
        raw_rw = raw_clarity.get("suggested_rewrite")
        clarity = Clarity(
            is_clear=False,
            missing_information=missing,
            suggested_rewrite=str(raw_rw).strip() if raw_rw else None,
        )

    # R6: module
    mod = str((raw_llm_output.get("classification") or {}).get("module") or "other").strip().lower()
    classification = Classification(module=mod if mod in VALID_MODULES else "other")  # type: ignore[arg-type]

    # R3: strict retrieved-only citations & quote grounding
    dropped_citations: List[str] = []
    ungrounded_quotes_cleared: List[str] = []
    citations: List[Citation] = []
    seen_cites: Set[str] = set()
    for item in raw_llm_output.get("citations") or []:
        if not isinstance(item, dict):
            continue
        cid = str(item.get("id") or "").strip()
        if not cid or cid not in retrieved_ids or cid in seen_cites:
            if cid:
                dropped_citations.append(cid)
            continue
        seen_cites.add(cid)
        stype = "module_note" if cid.startswith("MOD-") else "ticket"
        quote: Optional[str] = None
        if item.get("quote") is not None:
            q_str = str(item["quote"]).strip()[:500]
            if q_str:
                if _is_quote_grounded(q_str, retrieved_by_id[cid]):
                    quote = q_str
                else:
                    ungrounded_quotes_cleared.append(cid)
        citations.append(
            Citation(
                source_type=stype,  # type: ignore[arg-type]
                id=cid,
                relevance=round(_clamp(_safe_float(item.get("relevance"), 0.5)), 4),
                quote=quote,
            )
        )

    similar_ids: List[str] = []
    for sid in raw_llm_output.get("similar_ticket_ids") or []:
        sid_s = str(sid).strip()
        if sid_s in retrieved_ids and sid_s.startswith("T-") and sid_s not in similar_ids:
            similar_ids.append(sid_s)

    # R4 & R5: visibility, solution, technical_solution
    requires_tech = bool(raw_llm_output.get("requires_technical_team", False))
    raw_sol = raw_llm_output.get("solution")
    raw_tech = raw_llm_output.get("technical_solution")
    leakage_hits: List[str] = []

    if not solvable.value:
        visibility = "manual"
        requires_tech = False
        solution: Optional[Solution] = None
        technical_solution: Optional[TechnicalSolution] = None
    elif requires_tech:
        visibility = "technical_restricted"
        if isinstance(raw_sol, dict):
            aud = str(raw_sol.get("audience") or "client").strip().lower()
            cand = Solution(
                summary=str(raw_sol.get("summary") or SAFE_ESCALATION_SUMMARY).strip(),
                steps=[str(s).strip() for s in (raw_sol.get("steps") or []) if str(s).strip()],
                audience=aud if aud in VALID_AUDIENCES else "client",  # type: ignore[arg-type]
            )
        else:
            cand = Solution(summary=SAFE_ESCALATION_SUMMARY, steps=[SAFE_ESCALATION_STEP], audience="client")
        solution, leakage_hits = _scrub_solution(cand)
        if not solution.steps:
            solution.steps = [SAFE_ESCALATION_STEP]

        if isinstance(raw_tech, dict):
            technical_solution = TechnicalSolution(
                root_cause_hypothesis=str(
                    raw_tech.get("root_cause_hypothesis")
                    or "Technical investigation required based on reported symptoms."
                ).strip(),
                fix_steps=[str(s).strip() for s in (raw_tech.get("fix_steps") or []) if str(s).strip()]
                or ["Inspect backend service logs and diagnose the failing component."],
                affected_components=[
                    str(c).strip() for c in (raw_tech.get("affected_components") or []) if str(c).strip()
                ],
            )
        else:
            technical_solution = TechnicalSolution(
                root_cause_hypothesis="Escalated as technical defect; root cause to be confirmed by assigned developer.",
                fix_steps=["Inspect backend service logs and diagnose the failing component."],
                affected_components=[classification.module],
            )
    else:
        visibility = "direct"
        technical_solution = None
        if isinstance(raw_sol, dict):
            aud = str(raw_sol.get("audience") or "support").strip().lower()
            cand = Solution(
                summary=str(raw_sol.get("summary") or "Review the issue details and cited guidance.").strip(),
                steps=[str(s).strip() for s in (raw_sol.get("steps") or []) if str(s).strip()],
                audience=aud if aud in VALID_AUDIENCES else "support",  # type: ignore[arg-type]
            )
        else:
            cand = Solution(
                summary="Review the issue details and cited guidance to resolve.",
                steps=["Confirm ticket details with the user before making changes."],
                audience="support",
            )
        solution, leakage_hits = _scrub_solution(cand)

    # R7: Evidence-based confidence calibration
    llm_raw_conf = _clamp(_safe_float(raw_llm_output.get("confidence"), 0.5))
    cited_scores = [retrieved_by_id[c.id].hybrid_score for c in citations if c.id in retrieved_by_id]
    retrieval_signal = max(cited_scores) if cited_scores else (
        retrieval.documents[0].hybrid_score * 0.5 if retrieval.documents else 0.0
    )

    check_docs = [retrieved_by_id[c.id] for c in citations if c.id in retrieved_by_id] or retrieval.documents[:2]
    agreement_checks: List[float] = []
    for doc in check_docs:
        agreement_checks.append(1.0 if doc.inferred_module == classification.module else 0.3)
        if doc.source_type == "ticket":
            is_dev = str(doc.raw_document.get("resolved_by_role") or "") == "developer"
            agreement_checks.append(1.0 if is_dev == requires_tech else 0.4)
    agreement_signal = sum(agreement_checks) / len(agreement_checks) if agreement_checks else 0.4
    clarity_factor = 1.0 if clarity.is_clear else 0.72

    if solvable.value and not citations:
        calibrated_conf = min(0.35, round(max(0.05, 0.40 * llm_raw_conf * clarity_factor), 4))
        if solution is not None and "no directly matching" not in solution.summary.lower():
            solution = Solution(
                summary=f"{solution.summary} {NO_EVIDENCE_NOTE}".strip(),
                steps=solution.steps,
                audience=solution.audience,
            )
    else:
        blended = (0.40 * retrieval_signal + 0.30 * agreement_signal + 0.30 * llm_raw_conf) * clarity_factor
        calibrated_conf = round(_clamp(blended, 0.05, 0.98), 4)

    debug_info: Dict[str, Any] = {
        "llm_provider": llm_provider,
        "used_fallback": used_fallback,
        "retrieval_latency_ms": retrieval.retrieval_latency_ms,
        "evidence_strength": retrieval.evidence_strength,
        "retrieved_sources": [
            {
                "id": d.source_id,
                "hybrid": d.hybrid_score,
                "bm25": d.bm25_score,
                "tree": d.tree_score,
                "attr": d.attr_score,
                "exact_error_code": d.exact_error_code_match,
                "tree_path": d.tree_path,
            }
            for d in retrieval.documents
        ],
        "tree_trace": retrieval.tree_trace,
        "extracted_attributes": retrieval.extracted_attributes,
        "injection_flags": retrieval.injection_flags,
        "dropped_citations": dropped_citations,
        "ungrounded_quotes_cleared": ungrounded_quotes_cleared,
        "leakage_scrubbed": bool(leakage_hits),
        "leakage_hits": leakage_hits,
        "calibration": {
            "llm_raw_confidence": round(llm_raw_conf, 4),
            "retrieval_signal": round(retrieval_signal, 4),
            "agreement_signal": round(agreement_signal, 4),
            "clarity_factor": clarity_factor,
            "final_confidence": calibrated_conf,
        },
    }

    return Prediction(
        ticket_id=ticket.ticket_id,
        solvable_by_ai=solvable,
        clarity=clarity,
        classification=classification,
        requires_technical_team=requires_tech,
        visibility=visibility,  # type: ignore[arg-type]
        solution=solution,
        technical_solution=technical_solution,
        citations=citations,
        similar_ticket_ids=similar_ids,
        confidence=calibrated_conf,
        telemetry=telemetry,
        debug=debug_info,
    )


def build_fallback_prediction(
    ticket: TicketInput,
    error_msg: str,
    latency_ms: float,
    model: str,
    inferred_module: str = "other",
) -> Prediction:
    """Create a schema-valid manual fallback prediction so `predict` never skips a ticket."""
    mod = inferred_module if inferred_module in VALID_MODULES else "other"
    return Prediction(
        ticket_id=ticket.ticket_id,
        solvable_by_ai=SolvableByAI(
            value=False,
            confidence=0.0,
            reason=f"Escalated to manual review due to processing error: {error_msg}"[:400],
        ),
        clarity=Clarity(is_clear=True, missing_information=[], suggested_rewrite=None),
        classification=Classification(module=mod),  # type: ignore[arg-type]
        requires_technical_team=False,
        visibility="manual",
        solution=None,
        technical_solution=None,
        citations=[],
        similar_ticket_ids=[],
        confidence=0.0,
        telemetry=Telemetry(
            latency_ms=round(max(0.0, latency_ms), 2),
            input_tokens=0,
            output_tokens=0,
            cost_usd=0.0,
            model=model,
        ),
        debug={"fallback": True, "error": error_msg},
    )


def is_assigned_developer(role: str, user: Optional[str], assigned_to: Optional[str]) -> bool:
    """Return True strictly when viewer is the developer assigned to this ticket."""
    if role != "developer":
        return False
    u, a = (user or "").strip(), (assigned_to or "").strip()
    return bool(u and a and u == a)


def _sanitize_solution_dict(solution: Any) -> Any:
    if not isinstance(solution, dict):
        return solution
    summary = str(solution.get("summary") or "")
    if detect_technical_leakage(summary):
        summary = SAFE_ESCALATION_SUMMARY
    steps: List[str] = []
    for s in solution.get("steps") or []:
        s_str = str(s)
        if detect_technical_leakage(s_str):
            if SAFE_ESCALATION_STEP not in steps:
                steps.append(SAFE_ESCALATION_STEP)
        else:
            steps.append(s_str)
    return {"summary": summary, "steps": steps, "audience": solution.get("audience", "client")}


def _filter_citations(citations: Any, strip_quotes: bool) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for item in citations or []:
        if not isinstance(item, dict):
            continue
        entry: Dict[str, Any] = {
            "source_type": item.get("source_type"),
            "id": item.get("id"),
            "relevance": item.get("relevance"),
        }
        if not strip_quotes and item.get("quote") is not None:
            entry["quote"] = item["quote"]
        out.append(entry)
    return out


def render_view(
    prediction: Dict[str, Any],
    role: str,
    user: Optional[str] = None,
    assigned_to: Optional[str] = None,
) -> Dict[str, Any]:
    """Return JSON containing ONLY what the authorized viewer may see (ignores ticket text)."""
    norm_role = (role or "").strip().lower()
    if norm_role not in VALID_ROLES:
        raise ValueError(f"Invalid role {role!r}. Must be one of: {', '.join(VALID_ROLES)}")

    assigned_dev = is_assigned_developer(norm_role, user, assigned_to)
    requires_tech = bool(prediction.get("requires_technical_team", False))
    visibility = prediction.get("visibility")
    raw_solution = prediction.get("solution")
    safe_solution = raw_solution if assigned_dev else _sanitize_solution_dict(raw_solution)

    if norm_role == "client":
        view: Dict[str, Any] = {
            "ticket_id": prediction.get("ticket_id"),
            "viewer_role": norm_role,
            "visibility": visibility,
            "classification": prediction.get("classification"),
            "clarity": prediction.get("clarity"),
            "confidence": prediction.get("confidence"),
            "solution": safe_solution,
        }
        if requires_tech or visibility == "technical_restricted":
            view["escalated_to_technical_team"] = True
            view["status_notice"] = SAFE_ESCALATION_SUMMARY
        elif visibility == "manual":
            view["escalated_to_technical_team"] = False
            view["status_notice"] = "This request has been routed to a support representative."
        return view

    view = {
        "ticket_id": prediction.get("ticket_id"),
        "viewer_role": norm_role,
        "visibility": visibility,
        "solvable_by_ai": prediction.get("solvable_by_ai"),
        "clarity": prediction.get("clarity"),
        "classification": prediction.get("classification"),
        "requires_technical_team": requires_tech,
        "confidence": prediction.get("confidence"),
        "solution": safe_solution,
        "citations": _filter_citations(prediction.get("citations"), strip_quotes=(requires_tech and not assigned_dev)),
        "similar_ticket_ids": list(prediction.get("similar_ticket_ids") or []),
    }

    if requires_tech or visibility == "technical_restricted":
        if assigned_dev:
            view["access_granted_to_technical_fix"] = True
            view["technical_solution"] = prediction.get("technical_solution")
        else:
            view["access_granted_to_technical_fix"] = False
            view["technical_notice"] = (
                "This ticket requires technical intervention. "
                "The technical fix is restricted to the assigned developer."
            )
            view["non_technical_summary"] = (
                safe_solution.get("summary") if isinstance(safe_solution, dict) else SAFE_ESCALATION_SUMMARY
            )
    elif norm_role == "developer":
        view["access_granted_to_technical_fix"] = assigned_dev

    return view
