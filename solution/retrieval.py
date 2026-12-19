"""4-level Hierarchical Knowledge Tree, PageIndex-inspired Navigator, and Hybrid Vectorless Ranker."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .indexes import LoadedIndex
from .schemas import TicketInput
from .text_utils import (
    detect_prompt_injection,
    error_code_prefix_to_module,
    extract_error_codes,
    has_non_support_cues,
    has_technical_symptom_cues,
    normalize_module_hint,
    tokenize,
)

MODULES: Tuple[str, ...] = ("finance", "inventory", "sales", "procurement", "hr_payroll", "other")

MODULE_SUMMARIES: Dict[str, str] = {
    "finance": "Supplier bills, payments, cash book, bank upload/matching, month-end close, trial balance, petty cash, vouchers, expense claims, rounding balances.",
    "inventory": "Stock quantities, goods receipts, transfers, reservations, picking, batch quality hold, serial numbers, stock value run, counts, tool loans, shelf labels, use-by expiry.",
    "sales": "Customer orders, credit checks/limits, deliveries, e-invoicing, returns, credit drafts, price lists, discounts, quotes, delivery notes, packing messages, salesperson owner.",
    "procurement": "Purchase orders, approval history, requisitions, supplier records, order email, quote requests, supplier messages, pack size comparison, goods receipt tolerances, supplier catalogues.",
    "hr_payroll": "Employees, joining dates, pay plans, monthly payroll run, bank files, payslips, attendance, leave, department transfers, emergency contacts, staff badges, contracts.",
    "other": "Cross-module portal settings, sign-in default company, time zone, file attachments, audit exports, scheduled exports, and non-support requests (training, projects, hardware, pricing).",
}

MODULE_VOCAB: Dict[str, Dict[str, float]] = {
    "finance": {
        "bill": 1.2, "supplier bill": 2.5, "closed month": 2.5, "open month": 2.0,
        "cash book": 2.8, "bank": 1.6, "bank matching": 2.5, "bank upload": 2.5,
        "statement": 1.6, "booking date": 2.5, "value date": 2.2, "trial balance": 2.8,
        "month close": 2.5, "month end": 1.4, "accounting": 2.0, "petty cash": 3.0,
        "voucher": 2.8, "cashier": 2.4, "expense claim": 2.8, "claimant": 2.2,
        "controller": 1.8, "rounding": 2.0, "foreign money": 2.0, "separator": 2.0,
        "semicolon": 2.2, "spreadsheet": 1.0, "cancelled payment": 2.5, "payment draft": 2.5,
        "new year": 1.8, "balances": 1.6, "unpaid": 1.4, "reopen": 1.8, "receipts": 1.0,
        "invoice": 0.6, "ledger": 2.0, "finance": 2.0,
    },
    "inventory": {
        "stock": 1.8, "inventory": 2.0, "shelf": 2.2, "stores": 1.8, "storekeeper": 2.6,
        "reservation": 2.4, "reserved": 2.0, "free stock": 2.6, "stock value": 2.8,
        "valuation": 2.6, "count": 1.6, "count sheet": 2.5, "count unit": 2.5,
        "carton": 1.8, "batch": 2.2, "quality hold": 2.8, "inspection": 2.0,
        "serial": 2.4, "leading zero": 2.0, "starting zero": 2.2, "transfer": 1.8,
        "pallet": 2.2, "shelf label": 2.8, "label": 2.0, "large-letter": 2.6,
        "tool loan": 3.0, "loan card": 2.8, "due-back": 2.5, "hand-back": 2.5,
        "use-by": 2.8, "expiry": 2.4, "expired": 2.2, "disposal": 2.4, "crate": 2.2,
        "goods issue": 2.4, "below zero": 2.2, "negative stock": 2.4, "pick": 1.4,
    },
    "sales": {
        "customer": 1.4, "sales": 2.0, "credit check": 2.8, "credit limit": 2.8,
        "credit controller": 2.8, "credit draft": 2.6, "customer bill": 2.4,
        "government invoice": 2.8, "e-invoice": 2.8, "einv": 2.8, "price list": 2.8,
        "discount": 2.4, "show discount": 2.8, "delivery note": 2.6, "delivery contact": 2.6,
        "warehouse message": 2.8, "customer message": 2.8, "picking copy": 2.6,
        "quote": 1.8, "salesperson": 2.8, "call-back": 2.6, "order owner": 2.6,
        "document language": 2.8, "delivery address": 2.2, "retired address": 2.2,
        "return": 1.5, "half carton": 2.5, "fractional": 2.0, "order save": 2.4,
        "two drafts": 2.5, "customer copy": 2.4, "packing message": 2.6,
    },
    "procurement": {
        "procurement": 2.2, "buying": 2.2, "buyer": 2.2, "purchase order": 2.8,
        "requisition": 2.8, "buying request": 2.6, "approver": 2.0, "approval history": 2.6,
        "supplier": 1.4, "supplier record": 2.4, "supplier catalogue": 2.8,
        "supplier part": 2.6, "order email": 2.8, "quote request": 2.8,
        "supplier message": 2.8, "internal note": 2.4, "outgoing copy": 2.4,
        "pack size": 2.6, "quote comparison": 2.8, "extra goods": 2.5,
        "accepted quantity": 2.4, "goods receipt": 2.0, "receipt draft": 2.5,
        "abandoned receipt": 2.5, "reminder": 2.0, "closed order": 2.0,
        "po-pdf": 2.8, "order printer": 2.6, "three-way": 2.5, "departed supplier": 2.4,
        "old supplier": 2.2, "supplier address": 2.4, "extra": 0.6,
    },
    "hr_payroll": {
        "hr": 2.2, "payroll": 2.6, "employee": 2.2, "staff": 1.6, "salary": 2.8,
        "pay": 1.2, "pay plan": 2.8, "pay date": 2.8, "pay month": 2.6, "payslip": 3.0,
        "slip": 2.0, "wages": 2.4, "joining date": 2.8, "new joiner": 2.6,
        "first month": 2.4, "proration": 2.4, "bank file": 2.6, "attendance": 2.8,
        "clock record": 2.8, "leave": 2.2, "department": 1.8, "directory": 2.2,
        "emergency contact": 3.0, "contact sheet": 2.6, "staff badge": 2.8,
        "preferred name": 2.8, "legal name": 2.5, "contract": 2.0, "cut-off": 2.2,
        "old payslip": 2.8, "branding": 1.8, "logo": 1.6, "employment letter": 2.4,
    },
    "other": {
        "sign-in": 2.2, "default company": 2.8, "startup company": 2.6,
        "time zone": 2.8, "utc": 2.6, "slash": 2.4, "attach": 1.8, "attachment": 2.2,
        "auditor": 2.6, "audit history": 2.8, "timed export": 2.8, "export queue": 2.8,
        "vpn": 3.0, "scanner": 3.0, "keyboard layout": 3.0, "renewal price": 3.0,
        "licence": 2.8, "license": 2.8, "webshop": 2.8, "data migration": 3.0,
        "old data": 2.6, "new dashboard": 3.0, "training": 2.8, "ticket date": 2.4,
        "saved view": 2.4, "all tickets": 2.6, "rolling range": 2.4,
    },
}

WORKFLOW_DEFS: Dict[str, List[Tuple[str, str, Tuple[str, ...]]]] = {
    "finance": [
        ("supplier_bills_ap", "Supplier Bills & AP Posting", ("supplier", "bill", "post", "closed", "month", "date", "restriction", "draft", "reference", "abandon", "ap")),
        ("customer_payments_ar_bank", "Customer Payments, AR & Bank Matching", ("bank", "upload", "statement", "booking", "value", "match", "receipt", "cash", "book", "cancel", "payment", "rounding", "balance", "foreign", "ar", "show")),
        ("month_end_reporting", "Month-End Close & Financial Reports", ("close", "closing", "month", "end", "trial", "total", "report", "pdf", "font", "sheet", "column", "semicolon", "separator", "year", "estimate", "blank", "empty", "print")),
        ("petty_cash_expenses", "Petty Cash, Vouchers & Expense Claims", ("petty", "voucher", "cashier", "reception", "wide", "layout", "reason", "expense", "claim", "claimant", "return", "comment", "envelope")),
    ],
    "inventory": [
        ("goods_receipts_transfers", "Goods Receipts, Transfers & Expiry", ("transfer", "move", "destination", "arrival", "goods", "receipt", "post", "negative", "below", "zero", "issue", "use-by", "expir", "disposal", "crate")),
        ("deliveries_reservations_picking", "Deliveries, Reservations, Batch & Serials", ("delivery", "store", "reserve", "reservation", "free", "shelf", "batch", "quality", "hold", "inspection", "release", "pick", "serial", "zero", "import")),
        ("stock_valuation_counts", "Stock Valuation Runs & Cycle Counts", ("valuation", "value", "run", "wait", "block", "lock", "worker", "count", "sheet", "carton", "unit", "piece", "empty", "refresh")),
        ("tools_labels", "Tool Loans & Shelf Labels", ("tool", "loan", "borrower", "due-back", "hand-back", "return", "overdue", "cupboard", "label", "pallet", "repeat", "spooler", "queue", "large-letter", "small")),
    ],
    "sales": [
        ("orders_credit_pricing", "Orders, Quotes, Credit & Pricing", ("order", "credit", "limit", "controller", "price", "list", "discount", "quote", "salesperson", "owner", "save", "duplicate", "two", "draft", "timeout", "call-back")),
        ("delivery_shipping", "Sales Delivery, Packing & Addresses", ("delivery", "shipping", "note", "contact", "address", "retired", "default", "packing", "warehouse", "customer", "message", "picking", "carton", "half", "fraction", "van")),
        ("invoicing_returns", "Customer Invoicing, E-Invoice & Returns", ("invoice", "government", "token", "password", "login", "einv", "language", "heading", "bill", "reprint", "return", "draft", "link", "allocation")),
    ],
    "procurement": [
        ("purchase_orders_approvals", "Purchase Orders, Approvals & Reminders", ("order", "purchase", "approver", "approval", "history", "waiting", "convert", "requisition", "permission", "reminder", "closed", "pdf", "print", "line", "drop")),
        ("supplier_quotes_master", "Supplier Quotes, Catalogues & Master Data", ("quote", "request", "supplier", "message", "internal", "note", "outgoing", "attachment", "preview", "pack", "size", "comparison", "sample", "email", "depart", "address", "catalogue", "mapping", "part")),
        ("receiving_matching", "Receiving, Tolerances & Bill Matching", ("receipt", "receive", "goods", "extra", "accept", "tolerance", "amend", "abandon", "draft", "hold", "line", "match", "bill", "count", "disagree")),
    ],
    "hr_payroll": [
        ("onboarding_employee_records", "Onboarding, Transfers, Contacts & Badges", ("employee", "new", "joiner", "joining", "plan", "department", "transfer", "directory", "move", "emergency", "contact", "sheet", "saved", "pdf", "badge", "preferred", "legal", "contract", "download", "access")),
        ("attendance_leave", "Attendance & Leave Processing", ("attendance", "leave", "clock", "double", "twice", "retry", "upload", "summary", "refresh", "unapproved", "draft")),
        ("payroll_bank_payslips", "Payroll Run, Bank File & Payslips", ("payroll", "salary", "pay", "wage", "month", "first-month", "cut-off", "zero", "bank", "file", "account", "date", "payslip", "slip", "year", "logo", "brand", "publish", "login", "403")),
    ],
    "other": [
        ("portal_access_exports", "Portal Preferences, Access & Exports", ("sign-in", "company", "default", "time", "zone", "utc", "yesterday", "attach", "slash", "pdf", "audit", "auditor", "export", "queue", "preparing", "forever", "saved", "view", "filter", "recent", "ticket")),
        ("non_support_requests", "Non-Support Requests (Projects, Training, IT)", ("dashboard", "build", "feature", "project", "migration", "old", "data", "webshop", "connect", "training", "staff", "session", "renewal", "price", "licence", "license", "vpn", "scanner", "keyboard", "hardware")),
    ],
}

CONFIG_CATEGORY_CUES = (
    "setting", "layout", "filter", "default", "language", "permission", "access",
    "role", "password", "separator", "semicolon", "column", "text", "date filter",
    "time zone", "branding", "logo", "email", "address", "reminder", "show ",
    "discount", "warehouse message", "customer message", "supplier message",
    "badge name", "profile", "first data row", "date basis", "count unit",
    "item mapping", "large-letter", "wide voucher",
)

NON_SUPPORT_SOL_MARKERS = (
    "project team",
    "account manager",
    "outside erp support",
    "client's it team",
    "commercial quotation",
    "no broken screen",
    "no existing connection failure",
    "no erp document needed changing",
)


def _is_non_support_past_ticket(ticket: Dict[str, Any]) -> bool:
    sol = str(ticket.get("solution") or "").lower()
    if any(m in sol for m in NON_SUPPORT_SOL_MARKERS):
        return True
    return has_non_support_cues(f"{ticket.get('subject') or ''} {ticket.get('description') or ''}")


def infer_ticket_module(ticket: Dict[str, Any]) -> str:
    """Infer canonical ERP module without blindly trusting client-reported ticket['module']."""
    if _is_non_support_past_ticket(ticket):
        return "other"

    codes = [str(c).upper() for c in (ticket.get("error_codes") or []) if c] or extract_error_codes(
        f"{ticket.get('subject') or ''} {ticket.get('description') or ''}"
    )
    for code in codes:
        mod = error_code_prefix_to_module(code)
        if mod:
            return mod

    text = " ".join(
        str(ticket.get(k) or "") for k in ("subject", "description", "root_cause", "solution")
    ) + " " + " ".join(str(s) for s in (ticket.get("resolution_steps") or []))
    lower = text.lower()

    scores: Dict[str, float] = {m: 0.0 for m in MODULES}
    for mod, vocab in MODULE_VOCAB.items():
        for phrase, weight in vocab.items():
            if " " in phrase or "-" in phrase:
                if phrase in lower:
                    scores[mod] += weight
            elif re.search(rf"\b{re.escape(phrase)}\w*\b", lower):
                scores[mod] += weight

    hint = normalize_module_hint(ticket.get("module"))
    if hint and hint in scores:
        scores[hint] += 0.15  # Soft hint only

    best_mod = max(MODULES, key=lambda m: (scores[m], m == (hint or "")))
    return (hint or "other") if scores[best_mod] <= 0.2 else best_mod


def _assign_workflow(module: str, text: str, is_non_support: bool = False) -> str:
    if module == "other" and is_non_support:
        return "non_support_requests"
    defs = WORKFLOW_DEFS.get(module) or WORKFLOW_DEFS["other"]
    lower = text.lower()
    best_wf, best_score = defs[0][0], -1.0
    for wf_id, _, kws in defs:
        score = sum(1.0 + (0.3 if " " in kw or "-" in kw else 0.0) for kw in kws if kw in lower)
        if score > best_score:
            best_wf, best_score = wf_id, score
    return best_wf


def _assign_issue_category(ticket: Dict[str, Any], is_non_support: bool) -> str:
    if is_non_support:
        return "out_of_scope_escalation"
    if str(ticket.get("resolved_by_role") or "").lower() == "developer":
        return "technical_defect_or_service"
    text = " ".join(str(ticket.get(k) or "") for k in ("subject", "description", "root_cause", "solution")).lower()
    return "configuration_or_permissions" if any(c in text for c in CONFIG_CATEGORY_CUES) else "process_or_approval_workflow"


def _make_summary(text: str, max_len: int = 180) -> str:
    compact = re.sub(r"\s+", " ", text or "").strip()
    return compact if len(compact) <= max_len else compact[: max_len - 3].rstrip() + "..."


class HierarchicalKnowledgeTree:
    """4-level tree: ROOT -> ERP Module -> Workflow -> Issue Category -> Leaves."""

    def __init__(self, tree_dict: Optional[Dict[str, Any]] = None) -> None:
        self.root: Dict[str, Any] = tree_dict or {
            "node_id": "ROOT",
            "title": "ERP Support Knowledge Tree",
            "modules": {},
        }

    def build(
        self,
        tickets: List[Dict[str, Any]],
        module_notes: Dict[str, Dict[str, Any]],
    ) -> Dict[str, str]:
        modules_node: Dict[str, Any] = {
            mod: {
                "node_id": f"mod:{mod}",
                "module": mod,
                "module_note_id": f"MOD-{mod.upper()}" if mod != "other" else None,
                "summary": MODULE_SUMMARIES[mod],
                "workflows": {
                    wf_id: {
                        "node_id": f"{mod}/{wf_id}",
                        "title": wf_title,
                        "keywords": list(wf_kws),
                        "categories": {},
                    }
                    for wf_id, wf_title, wf_kws in WORKFLOW_DEFS[mod]
                },
            }
            for mod in MODULES
        }

        inferred_modules: Dict[str, str] = {}
        for ticket in sorted(tickets, key=lambda t: t["ticket_id"]):
            tid = ticket["ticket_id"]
            is_ns = _is_non_support_past_ticket(ticket)
            mod = infer_ticket_module(ticket)
            inferred_modules[tid] = mod

            full_text = " ".join(
                str(ticket.get(k) or "") for k in ("subject", "description", "root_cause", "solution")
            ) + " " + " ".join(str(s) for s in (ticket.get("resolution_steps") or []))

            wf_id = _assign_workflow(mod, full_text, is_non_support=is_ns)
            cat_id = _assign_issue_category(ticket, is_non_support=is_ns)
            leaf = {
                "node_id": f"leaf:{tid}",
                "source_id": tid,
                "source_type": "ticket",
                "title": str(ticket.get("subject") or tid),
                "summary": _make_summary(f"{ticket.get('description') or ''} | {ticket.get('root_cause') or ''}"),
                "keywords": sorted(set(tokenize(full_text, expand_synonyms=False)))[:30],
                "error_codes": sorted({str(c).upper() for c in (ticket.get("error_codes") or []) if c}),
                "resolved_by_role": str(ticket.get("resolved_by_role") or "support"),
            }
            modules_node[mod]["workflows"][wf_id]["categories"].setdefault(cat_id, []).append(leaf)

        for mod_id, note in sorted(module_notes.items()):
            mod = str(note.get("module") or "").lower()
            if mod not in modules_node:
                continue
            overview = str(note.get("overview_text") or "")
            if overview.strip():
                wf_id = _assign_workflow(mod, overview)
                modules_node[mod]["workflows"][wf_id]["categories"].setdefault("module_guidance", []).append(
                    {
                        "node_id": f"leaf:{mod_id}:overview",
                        "source_id": mod_id,
                        "source_type": "module_note",
                        "title": f"{mod_id} module overview",
                        "summary": _make_summary(overview, max_len=240),
                        "keywords": sorted(set(tokenize(overview, expand_synonyms=False)))[:35],
                        "error_codes": extract_error_codes(overview),
                        "resolved_by_role": "functional",
                    }
                )
            for idx, bullet in enumerate(note.get("bullets") or [], start=1):
                wf_id = _assign_workflow(mod, bullet)
                title = bullet.split(":", 1)[0].strip() if ":" in bullet else bullet[:60]
                modules_node[mod]["workflows"][wf_id]["categories"].setdefault("module_guidance", []).append(
                    {
                        "node_id": f"leaf:{mod_id}:call:{idx}",
                        "source_id": mod_id,
                        "source_type": "module_note",
                        "title": title,
                        "summary": _make_summary(bullet, max_len=220),
                        "keywords": sorted(set(tokenize(bullet, expand_synonyms=False)))[:25],
                        "error_codes": extract_error_codes(bullet),
                        "resolved_by_role": "functional",
                    }
                )

        for mod in MODULES:
            for wf_node in modules_node[mod]["workflows"].values():
                wf_node["categories"] = {
                    cat: sorted(leaves, key=lambda lf: lf["node_id"])
                    for cat, leaves in sorted(wf_node["categories"].items())
                }

        self.root = {"node_id": "ROOT", "title": "ERP Support Knowledge Tree", "modules": modules_node}
        return inferred_modules

    def to_dict(self) -> Dict[str, Any]:
        return self.root

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HierarchicalKnowledgeTree":
        return cls(tree_dict=data)


class TreeNavigator:
    """Lightweight PageIndex-inspired top-down beam navigator over the 4-level tree."""

    def __init__(self, tree: HierarchicalKnowledgeTree) -> None:
        self.tree = tree

    @staticmethod
    def _overlap(q_tokens: Set[str], target_tokens: Set[str], denom_cap: float = 8.0) -> float:
        shared = q_tokens & target_tokens
        return len(shared) / min(len(q_tokens), denom_cap) if shared else 0.0

    def navigate(
        self,
        ticket_text: str,
        reported_module: Optional[str] = None,
        beam_modules: int = 2,
        beam_workflows: int = 4,
        top_k: int = 12,
    ) -> Dict[str, Any]:
        modules_map: Dict[str, Any] = self.tree.root.get("modules", {})
        if not modules_map:
            return {"results": [], "trace": {"selected_modules": [], "selected_workflows": []}}

        q_tokens = set(tokenize(ticket_text, expand_synonyms=True))
        q_lower = ticket_text.lower()
        q_codes = set(extract_error_codes(ticket_text))
        hint_mod = normalize_module_hint(reported_module)
        ns_cues = has_non_support_cues(ticket_text)
        tech_cues = has_technical_symptom_cues(ticket_text)
        code_modules = {m for code in q_codes if (m := error_code_prefix_to_module(code))}

        # Level 1: Modules
        mod_scores: Dict[str, float] = {}
        for mod, mnode in modules_map.items():
            summary_toks = set(tokenize(mnode.get("summary", ""), expand_synonyms=True))
            score = 0.55 * self._overlap(q_tokens, summary_toks, denom_cap=6.0)
            vocab_hit = sum(
                weight
                for phrase, weight in MODULE_VOCAB.get(mod, {}).items()
                if (
                    phrase in q_lower
                    if (" " in phrase or "-" in phrase)
                    else bool(re.search(rf"\b{re.escape(phrase)}\w*\b", q_lower))
                )
            )
            score += min(0.75, vocab_hit * 0.14)
            if mod in code_modules:
                score += 0.90
            if mod == "other" and ns_cues:
                score += 0.80
            if hint_mod and mod == hint_mod:
                score += 0.08  # Soft hint only
            if q_codes:
                for wf_node in mnode.get("workflows", {}).values():
                    for leaves in wf_node.get("categories", {}).values():
                        if any(q_codes & set(lf.get("error_codes") or []) for lf in leaves):
                            score += 0.65
                            break
            mod_scores[mod] = round(score, 6)

        ranked_mods = sorted(mod_scores.items(), key=lambda kv: (-kv[1], kv[0]))
        selected_mods = [m for m, _ in ranked_mods[:beam_modules]]
        if (
            len(ranked_mods) > beam_modules
            and ranked_mods[beam_modules][1] >= 0.72 * max(ranked_mods[beam_modules - 1][1], 0.01)
            and ranked_mods[beam_modules][1] > 0
        ):
            selected_mods.append(ranked_mods[beam_modules][0])
        for cm in code_modules:
            if cm in modules_map and cm not in selected_mods:
                selected_mods.append(cm)
        if ns_cues and "other" in modules_map and "other" not in selected_mods:
            selected_mods.append("other")

        # Level 2: Workflows
        wf_candidates: List[Tuple[float, str, str, Dict[str, Any]]] = []
        for mod in selected_mods:
            mscore = mod_scores.get(mod, 0.0)
            for wf_id, wf_node in modules_map[mod].get("workflows", {}).items():
                wf_toks = set(
                    tokenize(" ".join(wf_node.get("keywords", [])) + " " + wf_node.get("title", ""), expand_synonyms=True)
                )
                wf_score = 0.40 * mscore + 0.60 * self._overlap(q_tokens, wf_toks, denom_cap=5.0)
                if q_codes and any(
                    q_codes & set(lf.get("error_codes") or [])
                    for leaves in wf_node.get("categories", {}).values()
                    for lf in leaves
                ):
                    wf_score += 0.85
                wf_candidates.append((wf_score, mod, wf_id, wf_node))

        wf_candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
        selected_wfs = wf_candidates[: max(beam_workflows, 4)]
        seen_wf = {(m, w) for _, m, w, _ in selected_wfs}
        if q_codes:
            for item in wf_candidates[len(selected_wfs) :]:
                _, mod, wf_id, wf_node = item
                if (mod, wf_id) not in seen_wf and any(
                    q_codes & set(lf.get("error_codes") or [])
                    for leaves in wf_node.get("categories", {}).values()
                    for lf in leaves
                ):
                    selected_wfs.append(item)
                    seen_wf.add((mod, wf_id))

        # Level 3 & 4: Categories & Leaves
        by_source: Dict[str, Dict[str, Any]] = {}
        for wf_score, mod, wf_id, wf_node in selected_wfs:
            for cat_id, leaves in wf_node.get("categories", {}).items():
                cat_boost = (
                    0.12 if (cat_id == "technical_defect_or_service" and (tech_cues or q_codes))
                    else (0.25 if (cat_id == "out_of_scope_escalation" and ns_cues)
                          else (0.08 if cat_id == "module_guidance" else 0.0))
                )
                for leaf in leaves:
                    leaf_codes = set(leaf.get("error_codes") or [])
                    leaf_toks = set(
                        tokenize(f"{leaf.get('title', '')} {leaf.get('summary', '')}", expand_synonyms=True)
                    ) | set(leaf.get("keywords") or [])
                    title_toks = set(tokenize(leaf.get("title", ""), expand_synonyms=True))
                    leaf_ov = self._overlap(q_tokens, leaf_toks, denom_cap=6.0)
                    title_ov = self._overlap(q_tokens, title_toks, denom_cap=4.0)
                    code_bonus = 0.90 if (q_codes and (q_codes & leaf_codes)) else 0.0
                    if code_bonus == 0.0 and leaf_ov < 0.08 and title_ov < 0.08:
                        continue

                    raw_score = 0.28 * wf_score + 0.42 * leaf_ov + 0.22 * title_ov + cat_boost + code_bonus
                    sid = leaf["source_id"]
                    existing = by_source.get(sid)
                    if existing is None or raw_score > existing["raw_score"]:
                        by_source[sid] = {
                            "source_id": sid,
                            "source_type": leaf["source_type"],
                            "raw_score": raw_score,
                            "tree_path": f"{mod} > {wf_id} > {cat_id} > {leaf['node_id']}",
                            "module_inferred": mod,
                            "workflow": wf_id,
                            "category": cat_id,
                            "matched_snippet": leaf.get("summary", ""),
                        }

        ranked = sorted(by_source.values(), key=lambda x: (-x["raw_score"], x["source_id"]))
        results = [
            {
                "source_id": item["source_id"],
                "source_type": item["source_type"],
                "rank": rank,
                "raw_score": round(item["raw_score"], 6),
                # Absolute saturation score: avoids rank-1 max_raw inflation on weak matches
                "score": round(min(1.0, item["raw_score"] / (item["raw_score"] + 0.90)), 6),
                "tree_path": item["tree_path"],
                "module_inferred": item["module_inferred"],
                "workflow": item["workflow"],
                "category": item["category"],
                "matched_snippet": item["matched_snippet"],
            }
            for rank, item in enumerate(ranked[:top_k], start=1)
        ]
        return {
            "results": results,
            "trace": {
                "module_scores": dict(ranked_mods),
                "selected_modules": selected_mods,
                "selected_workflows": [f"{m}/{w}" for _, m, w, _ in selected_wfs],
            },
        }


@dataclass
class RetrievedDocument:
    """A ranked, deduplicated knowledge-base source document."""

    source_id: str
    source_type: str  # "ticket" | "module_note"
    hybrid_score: float
    bm25_score: float
    tree_score: float
    attr_score: float
    tree_path: str
    inferred_module: str
    exact_error_code_match: bool
    matched_attributes: Dict[str, List[str]] = field(default_factory=dict)
    matched_snippet: str = ""
    raw_document: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievalResult:
    """Combined output of the 3-channel hybrid vectorless retriever."""

    documents: List[RetrievedDocument]
    extracted_attributes: Dict[str, Any]
    injection_flags: List[str]
    tree_trace: Dict[str, Any]
    retrieval_latency_ms: float
    evidence_strength: str  # "high" | "medium" | "low" | "none"


class HybridRetriever:
    """Fuses Tree Navigation, 5 Attribute Indexes, and BM25 with RRF + exact-code boost."""

    def __init__(self, loaded_index: LoadedIndex, rrf_k: int = 20) -> None:
        self.index = loaded_index
        self.navigator = TreeNavigator(loaded_index.tree)
        self.rrf_k = rrf_k

    def retrieve(self, ticket: TicketInput, top_k: int = 5) -> RetrievalResult:
        t0 = time.perf_counter()
        k = max(3, min(5, int(top_k)))
        query_text = ticket.combined_text()
        q_tokens = tokenize(query_text, expand_synonyms=True)
        injection_flags = detect_prompt_injection(query_text)

        tree_out = self.navigator.navigate(ticket_text=query_text, reported_module=ticket.module, top_k=15)
        attr_out = self.index.attributes.query(ticket_text=query_text, reported_module=ticket.module)
        bm25_out = self.index.bm25.search(q_tokens, top_k=15)

        tree_by_id = {r["source_id"]: r for r in tree_out["results"]}
        bm25_by_id = {r["source_id"]: r for r in bm25_out}
        attr_scores: Dict[str, float] = attr_out["scores"]
        exact_code_hits: Set[str] = set(attr_out["exact_error_code_hits"])
        matched_attrs: Dict[str, Dict[str, List[str]]] = attr_out["matched_attributes"]
        attr_rank = {
            sid: rank
            for rank, (sid, _) in enumerate(
                sorted(attr_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:15], start=1
            )
        }

        candidates = (
            set(tree_by_id)
            | set(bm25_by_id)
            | exact_code_hits
            | {sid for sid, sc in attr_scores.items() if sc >= 0.15}
        ) & self.index.valid_source_ids

        max_rrf = 3.0 / (self.rrf_k + 1.0)
        scored: List[RetrievedDocument] = []
        for sid in candidates:
            raw_doc = self.index.documents[sid]
            source_type = "module_note" if sid.startswith("MOD-") else "ticket"
            b_entry = bm25_by_id.get(sid)
            t_entry = tree_by_id.get(sid)
            b_score = float(b_entry["score"]) if b_entry else 0.0
            t_score = float(t_entry["score"]) if t_entry else 0.0
            a_score = float(attr_scores.get(sid, 0.0))

            rrf = (
                (1.0 / (self.rrf_k + int(b_entry["rank"])) if b_entry else 0.0)
                + (1.0 / (self.rrf_k + int(t_entry["rank"])) if t_entry else 0.0)
                + (1.0 / (self.rrf_k + attr_rank[sid]) if sid in attr_rank else 0.0)
            )
            fused = 0.40 * b_score + 0.30 * t_score + 0.20 * a_score + 0.10 * (rrf / max_rrf)
            is_exact = sid in exact_code_hits
            fused = min(1.0, max(fused, 0.85) + 0.12) if is_exact else min(1.0, fused)

            inf_mod = (
                str(raw_doc.get("module") or sid.replace("MOD-", "").lower())
                if source_type == "module_note"
                else self.index.inferred_modules.get(sid, "other")
            )
            scored.append(
                RetrievedDocument(
                    source_id=sid,
                    source_type=source_type,
                    hybrid_score=round(fused, 4),
                    bm25_score=round(b_score, 4),
                    tree_score=round(t_score, 4),
                    attr_score=round(a_score, 4),
                    tree_path=t_entry["tree_path"] if t_entry else f"{inf_mod} > (lexical/attr)",
                    inferred_module=inf_mod,
                    exact_error_code_match=is_exact,
                    matched_attributes=matched_attrs.get(sid, {}),
                    matched_snippet=(b_entry or t_entry or {}).get("matched_snippet", ""),
                    raw_document=raw_doc,
                )
            )

        scored.sort(key=lambda d: (-int(d.exact_error_code_match), -d.hybrid_score, -d.bm25_score, d.source_id))
        selected = scored[:k]

        # Diversity guardrail: keep a strong module note visible alongside tickets
        if not any(d.source_type == "module_note" for d in selected) and len(scored) > k:
            best_mod = next((d for d in scored[k:] if d.source_type == "module_note"), None)
            if best_mod and best_mod.hybrid_score >= 0.20:
                for idx in range(len(selected) - 1, -1, -1):
                    if not selected[idx].exact_error_code_match:
                        selected[idx] = best_mod
                        break

        selected.sort(key=lambda d: (-int(d.exact_error_code_match), -d.hybrid_score, d.source_id))
        top_score = selected[0].hybrid_score if selected else 0.0
        strength = (
            "none" if (not selected or top_score < 0.18)
            else ("high" if (any(d.exact_error_code_match for d in selected) or top_score >= 0.58)
                  else ("medium" if top_score >= 0.38 else "low"))
        )
        return RetrievalResult(
            documents=selected,
            extracted_attributes=attr_out["extracted"],
            injection_flags=injection_flags,
            tree_trace=tree_out["trace"],
            retrieval_latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            evidence_strength=strength,
        )
