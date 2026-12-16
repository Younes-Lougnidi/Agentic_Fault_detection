"""Interactive / demo CLI showing BM25 search and ML-prediction diagnostic grounding."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.models import MLPrediction
from rag.pipeline import DiagnosticRAGPipeline

DEMO_SCENARIOS: dict[str, MLPrediction] = {
    "misalignment": MLPrediction(
        asset_id="P-102",
        motor_model="MG160MA",
        pump_model="NK80-250",
        fault_detected=True,
        fault_type="misalignment",
        confidence=0.82,
        severity_level=3,
        secondary_hypotheses={"loose_foot": 0.09, "bearing_outer_race": 0.04},
        behaviour_state="Abnormal",
        health_index=74.0,
        velocity_rms_mm_s=3.9,
        envelope_ge=0.8,
        operating_speed_rpm=1470.0,
        load_percent=85.0,
        temperature_c=58.0,
        days_to_alarm=12,
        sensor_evidence=[
            "2X (49.0 Hz) exceeds 1X (24.5 Hz) at motor DE",
            "High axial vibration on both motor DE and pump DE",
            "Envelope acceleration within normal baseline (0.8 gE; no elevated BPFO/BPFI impacting observed)",
        ],
    ),
    "bearing_severe": MLPrediction(
        asset_id="P-204",
        motor_model="MG180MB",
        pump_model="NK80-160",
        fault_detected=True,
        fault_type="bearing_outer_race",
        confidence=0.94,
        severity_level=5,
        secondary_hypotheses={"grease_contamination": 0.04},
        behaviour_state="Abnormal",
        health_index=28.0,
        velocity_rms_mm_s=6.4,
        envelope_ge=5.8,
        operating_speed_rpm=2950.0,
        load_percent=92.0,
        temperature_c=79.0,
        days_to_alarm=2,
        sensor_evidence=[
            "Strong BPFO harmonics in envelope spectrum at motor DE bearing",
            "High kurtosis and crest factor 6.2",
            "Elevated bearing housing temperature (79 C)",
        ],
    ),
    "cavitation": MLPrediction(
        asset_id="P-105",
        motor_model="MG160MA",
        pump_model="NK80-250",
        fault_detected=True,
        fault_type="cavitation",
        confidence=0.88,
        severity_level=4,
        secondary_hypotheses={"impeller_damage": 0.08},
        behaviour_state="Abnormal",
        health_index=44.0,
        velocity_rms_mm_s=5.1,
        envelope_ge=3.4,
        operating_speed_rpm=1475.0,
        load_percent=105.0,
        temperature_c=42.0,
        days_to_alarm=4,
        sensor_evidence=[
            "Broadband high-frequency random noise floor 1-8 kHz on pump casing",
            "Elevated VPF sideband skirt and fluctuating discharge pressure",
        ],
    ),
    "healthy": MLPrediction(
        asset_id="P-101",
        motor_model="MG160MA",
        pump_model="NK80-250",
        fault_detected=False,
        fault_type="healthy",
        confidence=0.97,
        severity_level=0,
        behaviour_state="Normal",
        health_index=94.5,
        velocity_rms_mm_s=1.1,
        envelope_ge=0.4,
        operating_speed_rpm=1472.0,
        load_percent=78.0,
        temperature_c=46.0,
        sensor_evidence=["All spectral indicators within learned healthy band"],
    ),
}


def load_pipeline() -> DiagnosticRAGPipeline:
    index_path = ROOT / "data" / "bm25_index.json"
    if index_path.exists():
        return DiagnosticRAGPipeline.from_index_file(index_path)
    return DiagnosticRAGPipeline.from_directories(
        ROOT / "Datasheets", ROOT / "knowledge_base", save_index_to=index_path
    )


def print_report(scenario_name: str, pipeline: DiagnosticRAGPipeline) -> None:
    pred = DEMO_SCENARIOS[scenario_name]
    report = pipeline.explain_ml_prediction(pred)

    print("=" * 88)
    print(f"SCENARIO: {scenario_name.upper()}")
    print("=" * 88)
    print(report.summary)
    print("\n--- Equipment OEM Context ---")
    for line in report.equipment_context:
        print(f"  * {line}")
    print("\n--- Diagnostic & ISO 20816-3 Verification ---")
    for line in report.diagnostic_verification:
        print(f"  * {line}")
    print("\n--- Recommended Engineering Actions ---")
    for line in report.recommended_actions:
        print(f"  * {line}")
    print("\n--- OEM Spare Parts & Service References ---")
    for line in report.spare_parts_references:
        print(f"  * {line}")
    print("\n--- Grounded BM25 Citations ---")
    for cit in report.citations:
        pages = f" p.{','.join(str(p) for p in cit.page_numbers)}" if cit.page_numbers else ""
        print(f"  [{cit.aspect}] {cit.chunk_id} | {cit.source_file}{pages} | {cit.section} (score={cit.score})")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="OCP BM25 RAG Query & Diagnostic Demo")
    parser.add_argument("--query", "-q", type=str, help="Run a free-text BM25 query")
    parser.add_argument("--top-k", "-k", type=int, default=5, help="Number of results for --query")
    parser.add_argument(
        "--scenario",
        "-s",
        choices=[*DEMO_SCENARIOS.keys(), "all"],
        default=None,
        help="Run a simulated ML prediction diagnostic scenario",
    )
    args = parser.parse_args()

    pipeline = load_pipeline()

    if args.query:
        results = pipeline.search(args.query, top_k=args.top_k)
        print(f"Query: {args.query!r} -> {len(results)} hits\n")
        for rank, res in enumerate(results, start=1):
            c = res.chunk
            pages = f" p.{','.join(str(p) for p in c.page_numbers)}" if c.page_numbers else ""
            print(f"{rank}. [{res.score:.2f}] {c.chunk_id} ({c.source_file}{pages}) — {c.section}")
            print(f"   Equipment: {c.equipment_id} | Type: {c.doc_type} | Matched: {', '.join(res.matched_terms)}")
            preview = " ".join(c.content.splitlines()[:4])
            print(f"   Preview: {preview[:220]}...\n")
        return

    scenario = args.scenario or "misalignment"
    if scenario == "all":
        for name in DEMO_SCENARIOS:
            print_report(name, pipeline)
    else:
        print_report(scenario, pipeline)


if __name__ == "__main__":
    main()
