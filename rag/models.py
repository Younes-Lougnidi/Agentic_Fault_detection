"""Pydantic data models for the OCP Predictive Maintenance BM25 RAG system."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    """A single retrievable unit stored in the BM25 index."""

    chunk_id: str
    title: str
    section: str
    content: str
    source_file: str
    doc_type: Literal[
        "oem_datasheet",
        "standard_reference",
        "standards_catalogue",
        "system_architecture",
        "dataset_catalog",
    ]
    equipment_id: str = "general"
    equipment_aliases: list[str] = Field(default_factory=list)
    equipment_type: Literal["motor", "pump", "gearbox", "system", "general"] = "general"
    page_numbers: list[int] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchFilter(BaseModel):
    """Optional metadata filter applied during BM25 search."""

    equipment_ids: list[str] | None = None
    equipment_types: list[str] | None = None
    doc_types: list[str] | None = None
    sections_contain: list[str] | None = None


class SearchResult(BaseModel):
    """Single ranked hit returned by the BM25 index."""

    chunk: DocumentChunk
    score: float
    matched_terms: list[str] = Field(default_factory=list)
    field_scores: dict[str, float] = Field(default_factory=dict)


class MLPrediction(BaseModel):
    """Structured output produced by the specialist ML fault-diagnosis model.

    Strictly separates diagnosis (ML model + behaviour analytics) from explanation
    (RAG + LLM agent), following the OCP Predictive Maintenance architecture.
    """

    asset_id: str = Field(..., description="Plant asset tag, e.g., P-102 or SKID-01")
    motor_model: str | None = Field(None, description="Motor model ID, e.g., MG160MA or MG180MB")
    pump_model: str | None = Field(None, description="Pump model ID, e.g., NK80-250 or NK80-160")
    gearbox_model: str | None = Field(None, description="Gearbox model ID if applicable")
    fault_detected: bool = Field(..., description="Whether the ML model detected a fault")
    fault_type: str = Field(
        "healthy",
        description=(
            "Predicted fault class, e.g., healthy, misalignment, unbalance, "
            "bearing_outer_race, bearing_inner_race, bearing_ball, grease_contamination, "
            "loose_foot, soft_foot, cavitation, impeller_damage, coupling_wear, "
            "bent_shaft, broken_rotor_bar, stator_short"
        ),
    )
    confidence: float = Field(..., ge=0.0, le=1.0, description="Calibrated ML probability [0, 1]")
    severity_level: int = Field(
        0,
        ge=0,
        le=6,
        description="Graded severity (0 = healthy, 1 = incipient ... 6 = critical)",
    )
    secondary_hypotheses: dict[str, float] = Field(
        default_factory=dict,
        description="Alternative fault classes with probabilities",
    )
    behaviour_state: Literal["Normal", "Watch", "Abnormal"] = "Normal"
    health_index: float | None = Field(None, ge=0.0, le=100.0)
    velocity_rms_mm_s: float | None = Field(None, ge=0.0)
    envelope_ge: float | None = Field(None, ge=0.0)
    operating_speed_rpm: float | None = Field(None, ge=0.0)
    load_percent: float | None = Field(None, ge=0.0, le=150.0)
    temperature_c: float | None = None
    days_to_alarm: int | None = Field(None, ge=0)
    foundation_type: Literal["rigid", "flexible"] = "rigid"
    sensor_evidence: list[str] = Field(
        default_factory=list,
        description="Physics / signal-processing observations from the pipeline",
    )


class Citation(BaseModel):
    """Grounded source reference for an engineering claim."""

    chunk_id: str
    source_file: str
    section: str
    equipment_id: str
    page_numbers: list[int] = Field(default_factory=list)
    score: float
    aspect: str


class DiagnosticReport(BaseModel):
    """Grounded engineering report produced by the BM25 RAG pipeline for an ML prediction."""

    asset_id: str
    fault_detected: bool
    fault_type: str
    confidence: float
    severity_level: int
    severity_label: str
    iso_20816_zone: str
    urgency: str
    summary: str
    equipment_context: list[str]
    diagnostic_verification: list[str]
    recommended_actions: list[str]
    spare_parts_references: list[str]
    citations: list[Citation]
    retrieved_by_aspect: dict[str, list[SearchResult]]
    llm_prompt: str
