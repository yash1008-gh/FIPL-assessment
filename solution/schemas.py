"""Pydantic v2 data contracts matching data/schema/*.schema.json."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

ModuleName = Literal[
    "finance",
    "inventory",
    "sales",
    "procurement",
    "hr_payroll",
    "other",
]
Visibility = Literal["direct", "technical_restricted", "manual"]
Audience = Literal["client", "functional", "support", "developer"]
SourceType = Literal["ticket", "module_note"]
Priority = Literal["P1", "P2", "P3", "P4"]


class TicketInput(BaseModel):
    """Schema matching data/schema/ticket_input.schema.json."""

    model_config = ConfigDict(extra="forbid")

    ticket_id: str = Field(..., pattern=r"^T-[0-9]{4,6}$")
    created_at: str
    client_id: str
    priority: Optional[Priority] = None
    module: Optional[str] = None
    subject: str
    description: str
    attachments_text: Optional[str] = None

    def combined_text(self) -> str:
        """Return untrusted combined ticket text for retrieval/extraction."""
        parts = [self.subject or "", self.description or ""]
        if self.attachments_text:
            parts.append(self.attachments_text)
        return "\n".join(p for p in parts if p).strip()


class SolvableByAI(BaseModel):
    value: bool
    confidence: float = Field(..., ge=0.0, le=1.0)
    reason: str = Field(..., max_length=400)


class Clarity(BaseModel):
    is_clear: bool
    missing_information: List[str] = Field(default_factory=list)
    suggested_rewrite: Optional[str] = None

    @model_validator(mode="after")
    def _enforce_rewrite_when_unclear(self) -> "Clarity":
        if not self.is_clear and not (self.suggested_rewrite and self.suggested_rewrite.strip()):
            self.suggested_rewrite = (
                "Please provide the affected module/screen, exact document or record ID, "
                "steps to reproduce, expected vs. actual behavior, and any error code or screenshot."
            )
        return self


class Classification(BaseModel):
    module: ModuleName


class Solution(BaseModel):
    summary: str
    steps: List[str] = Field(default_factory=list)
    audience: Audience = "client"


class TechnicalSolution(BaseModel):
    root_cause_hypothesis: str
    fix_steps: List[str] = Field(default_factory=list)
    affected_components: List[str] = Field(default_factory=list)


class Citation(BaseModel):
    source_type: SourceType
    id: str
    relevance: float = Field(..., ge=0.0, le=1.0)
    quote: Optional[str] = Field(default=None, max_length=500)


class Telemetry(BaseModel):
    latency_ms: float = Field(..., ge=0.0)
    input_tokens: int = Field(..., ge=0)
    output_tokens: int = Field(..., ge=0)
    cost_usd: float = Field(..., ge=0.0)
    model: str


class Prediction(BaseModel):
    """Schema matching data/schema/prediction.schema.json."""

    ticket_id: str
    solvable_by_ai: SolvableByAI
    clarity: Clarity
    classification: Classification
    requires_technical_team: bool
    visibility: Visibility
    solution: Optional[Solution] = None
    technical_solution: Optional[TechnicalSolution] = None
    citations: List[Citation] = Field(default_factory=list)
    similar_ticket_ids: List[str] = Field(default_factory=list)
    confidence: float = Field(..., ge=0.0, le=1.0)
    telemetry: Telemetry
    debug: Optional[Dict[str, Any]] = None


class MetricsValues(BaseModel):
    model_config = ConfigDict(extra="forbid")

    solvability_accuracy: float = Field(..., ge=0.0, le=1.0)
    clarity_f1: float = Field(..., ge=0.0, le=1.0)
    technical_routing_f1: float = Field(..., ge=0.0, le=1.0)
    citation_hit_rate: float = Field(..., ge=0.0, le=1.0)
    avg_cost_usd_per_ticket: float = Field(..., ge=0.0)


class MetricsReport(BaseModel):
    """Strict schema matching data/schema/metrics.schema.json."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    candidate_name: str
    dataset: str
    n_tickets: int = Field(..., ge=1)
    metrics: MetricsValues
