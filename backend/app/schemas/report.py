"""Pydantic v2 schemas for persisted analysis reports and history listings."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ReportSummary(BaseModel):
    """Compact summary item returned when listing saved analysis reports."""

    report_id: str
    report_type: str
    media_id: str | None = None
    created_at: str
    summary: dict[str, Any] = Field(default_factory=dict)


class ReportListResponse(BaseModel):
    """Paginated list of persisted analysis report summaries."""

    items: list[ReportSummary] = Field(default_factory=list)
    total: int = Field(ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)


class ReportDeleteResponse(BaseModel):
    """Outcome of deleting a single persisted report JSON."""

    deleted: bool = True
    report_id: str


class ReportClearResponse(BaseModel):
    """Outcome of clearing all persisted report JSON files."""

    cleared: bool = True
    deleted_count: int = Field(ge=0)
