"""Automated verification suite for the OCP Predictive Maintenance BM25F RAG system."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.bm25 import BM25FIndex
from rag.models import MLPrediction, SearchFilter
from rag.pipeline import DiagnosticRAGPipeline, evaluate_iso_20816_3


class TestBM25RAGSystem(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.index_path = ROOT / "data" / "bm25_index.json"
        cls.pipeline = DiagnosticRAGPipeline.from_directories(
            ROOT / "Datasheets",
            ROOT / "knowledge_base",
            save_index_to=cls.index_path,
        )

    def test_corpus_covers_all_datasheets_and_knowledge_docs(self) -> None:
        sources = {c.source_file for c in self.pipeline.index.chunks}
        expected = {
            "Motor_MG160MA_datasheet.pdf",
            "Motor_MG180MB_datasheet.pdf",
            "Pump_NK80-160_datasheet.pdf",
            "Pump_NK80-250_datasheet.pdf",
            "ocp_system_architecture.md",
            "vibration_datasets_catalog.md",
            "iso_20816_fault_diagnostics.md",
            "standards_and_sources_catalogue.md",
        }
        self.assertTrue(expected.issubset(sources), f"Missing sources: {expected - sources}")
        # Governance/eval files must stay strictly outside the retrieval corpus
        self.assertNotIn("RAG-suitability-audit.md", sources)
        self.assertNotIn("expert-evaluation-cases.json", sources)
        self.assertNotIn("sources.json", sources)

    def test_audit_guardrails_and_french_retrieval(self) -> None:
        cases = [
            ("Use ABB Table 6.1 to select motor insulation", "standards_and_sources_catalogue"),
            ("Is ISO 13373-9:2017 the latest motor diagnostic standard?", "standards_and_sources_catalogue"),
            ("Does acceptable ISO 20816-3 overall vibration rule out bearing damage?", "standards_and_sources_catalogue"),
            ("Does sampling ADXL335 at 50 kHz cover 10 kHz bandwidth?", "standards_and_sources_catalogue"),
            ("Un pic à deux fois la vitesse suffit-il pour confirmer un désalignement ?", "standards_and_sources_catalogue"),
        ]
        for q, expected_prefix in cases:
            hits = self.pipeline.search(q, top_k=3)
            self.assertTrue(
                any(h.chunk.chunk_id.startswith(expected_prefix) for h in hits),
                f"Query {q!r} missed {expected_prefix!r}; got {[h.chunk.chunk_id for h in hits]}",
            )

    def test_all_chunks_respect_max_chunk_size(self) -> None:
        oversized = [
            (c.chunk_id, len(c.content))
            for c in self.pipeline.index.chunks
            if len(c.content) > 2000
        ]
        self.assertEqual(oversized, [], f"Chunks exceeded max_chunk_size=2000: {oversized}")

    def test_ordering_data_key_values_merged_cleanly(self) -> None:
        hits = self.pipeline.search(
            "MG160MA Bearing DE 6309.Z.C4 relubrication interval",
            top_k=3,
            search_filter=SearchFilter(equipment_ids=["MG160MA"], doc_types=["oem_datasheet"]),
        )
        self.assertTrue(hits)
        combined = "\n".join(h.chunk.content for h in hits)
        self.assertIn("Bearing DE: 6309.Z.C4", combined)
        self.assertIn("Relubrication interval: 14000", combined)

    def test_index_save_and_load_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "test_index.json"
            self.pipeline.index.save(p)
            reloaded = BM25FIndex.load(p)
            self.assertEqual(reloaded.num_docs, self.pipeline.index.num_docs)

            q = "NK80-250 coupling spare part 96579802"
            r1 = self.pipeline.index.search(q, top_k=3)
            r2 = reloaded.search(q, top_k=3)
            self.assertEqual([h.chunk.chunk_id for h in r1], [h.chunk.chunk_id for h in r2])
            self.assertEqual([h.score for h in r1], [h.score for h in r2])

    def test_precision_on_domain_queries(self) -> None:
        cases: list[tuple[str, str, int]] = [
            ("IEC 60034-14 vibration limit MG180MB", "mg180mb_vibration_report", 1),
            ("NK80-250 coupling kit 96579802", "nk80-250_spares_01", 1),
            ("NK80-160 bearing kit 96579598", "nk80-160_spares_01", 1),
            ("MG180MB bearing kit 96796811 6310.Z.C4", "mg180mb_spares_01", 1),
            ("cavitation vibration signature NPSH", "iso_20816_fault_diagnostics", 1),
            ("ADXL1005 sensor bandwidth kHz magnet", "ocp_system_architecture", 1),
            ("NLN-EMP navy motor pump severities", "vibration_datasets_catalog", 1),
            ("broken rotor bar MCSA sideband slip", "iso_20816_fault_diagnostics", 1),
        ]
        for query, expected_prefix, max_rank in cases:
            hits = self.pipeline.search(query, top_k=max_rank)
            self.assertTrue(hits, f"No hits for query: {query}")
            matched = any(h.chunk.chunk_id.startswith(expected_prefix) for h in hits)
            self.assertTrue(
                matched,
                f"Query {query!r} expected prefix {expected_prefix!r} in top {max_rank}, "
                f"got {[h.chunk.chunk_id for h in hits]}",
            )

    def test_metadata_filters(self) -> None:
        hits = self.pipeline.search(
            "bearing kit",
            top_k=5,
            search_filter=SearchFilter(equipment_ids=["NK80-160"], doc_types=["oem_datasheet"]),
        )
        self.assertTrue(hits)
        for h in hits:
            self.assertEqual(h.chunk.equipment_id, "NK80-160")
            self.assertEqual(h.chunk.doc_type, "oem_datasheet")

    def test_iso_20816_3_classification(self) -> None:
        self.assertIn("Zone A", evaluate_iso_20816_3(1.1, is_pump_train=True))
        self.assertIn("Zone B", evaluate_iso_20816_3(3.9, is_pump_train=True))
        self.assertIn("Zone C", evaluate_iso_20816_3(5.8, is_pump_train=True))
        self.assertIn("Zone D", evaluate_iso_20816_3(8.2, is_pump_train=True))
        self.assertIn("Zone C", evaluate_iso_20816_3(3.5, is_pump_train=False, foundation_type="rigid"))

    def test_ml_prediction_misalignment_report(self) -> None:
        pred = MLPrediction(
            asset_id="P-102",
            motor_model="MG160MA",
            pump_model="NK80-250",
            fault_detected=True,
            fault_type="misalignment",
            confidence=0.82,
            severity_level=3,
            behaviour_state="Abnormal",
            health_index=74.0,
            velocity_rms_mm_s=3.9,
            sensor_evidence=["2X exceeds 1X at motor DE", "High axial vibration"],
        )
        report = self.pipeline.explain_ml_prediction(pred)
        self.assertTrue(report.fault_detected)
        self.assertEqual(report.severity_level, 3)
        self.assertIn("Zone B", report.iso_20816_zone)
        self.assertIn("MG160MA", report.summary)
        self.assertIn("NK80-250", report.summary)
        # Ensure both motor and pump OEM context were grounded
        eq_ctx = "\n".join(report.equipment_context)
        self.assertIn("MG160MA", eq_ctx)
        self.assertIn("NK80-250", eq_ctx)
        # Ensure misalignment action is present and bearing-replacement action did NOT bleed in
        actions_text = "\n".join(report.recommended_actions).lower()
        self.assertIn("alignment", actions_text)
        self.assertNotIn("flush/regrease", actions_text)
        # Ensure governance rule is embedded in the LLM prompt
        self.assertIn("NEVER invent or contradict the ML fault diagnosis", report.llm_prompt)
        self.assertGreaterEqual(len(report.citations), 5)

    def test_ml_prediction_severe_bearing_report(self) -> None:
        pred = MLPrediction(
            asset_id="P-204",
            motor_model="MG180MB",
            pump_model="NK80-160",
            fault_detected=True,
            fault_type="bearing_outer_race",
            confidence=0.94,
            severity_level=5,
            behaviour_state="Abnormal",
            health_index=28.0,
            velocity_rms_mm_s=6.4,
            sensor_evidence=["BPFO harmonics in envelope spectrum"],
        )
        report = self.pipeline.explain_ml_prediction(pred)
        self.assertEqual(report.severity_level, 5)
        self.assertIn("Zone C", report.iso_20816_zone)
        spares_text = "\n".join(report.spare_parts_references)
        self.assertTrue(
            "96796811" in spares_text or "96579598" in spares_text or "6310" in spares_text,
            f"Expected MG180MB/NK80-160 bearing kit in spares_text, got: {spares_text}",
        )

    def test_ml_prediction_healthy_report(self) -> None:
        pred = MLPrediction(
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
        )
        report = self.pipeline.explain_ml_prediction(pred)
        self.assertFalse(report.fault_detected)
        self.assertEqual(report.severity_level, 0)
        self.assertIn("NO FAULT DETECTED", report.summary)
        self.assertIn("Zone A", report.iso_20816_zone)

    def test_fastapi_endpoints_import_and_execute(self) -> None:
        from rag.api import DiagnoseRequest, SearchRequest, diagnose, health, search

        h = health()
        self.assertEqual(h["status"], "ok")
        self.assertGreater(h["indexed_chunks"], 50)

        s_res = search(SearchRequest(query="MG160MA UNIREX N3", top_k=2))
        self.assertTrue(s_res)

        d_res = diagnose(
            DiagnoseRequest(
                prediction=MLPrediction(
                    asset_id="P-102",
                    motor_model="MG160MA",
                    pump_model="NK80-250",
                    fault_detected=True,
                    fault_type="cavitation",
                    confidence=0.88,
                    severity_level=4,
                    velocity_rms_mm_s=5.1,
                )
            )
        )
        self.assertEqual(d_res.fault_type, "cavitation")
        self.assertIn("Zone C", d_res.iso_20816_zone)

    def test_ground_truth_evaluation_recall_metrics(self) -> None:
        from scripts.evaluate_rag import evaluate

        gt_path = ROOT / "eval" / "ground_truth.json"
        report = evaluate(self.pipeline.index, gt_path, ks=[3, 5, 10])
        self.assertEqual(report["num_queries"], 30)
        self.assertGreaterEqual(report["chunk_recall_pct"]["Recall@3"], 80.0)
        self.assertGreaterEqual(report["chunk_recall_pct"]["Recall@5"], 85.0)
        self.assertGreaterEqual(report["chunk_recall_pct"]["Recall@10"], 90.0)

    def test_llm_dotenv_config_and_qa_prompt(self) -> None:
        import os
        from unittest.mock import patch

        from rag.llm import GeminiConfig, generate_response, resolve_gemini_config

        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                "GEMINI_API_KEY=test-key-123\nGEMINI_MODEL=gemini-3.5-flash-lite\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                cfg = resolve_gemini_config(env_file)
                self.assertIsNotNone(cfg)
                assert cfg is not None
                self.assertEqual(cfg.api_key, "test-key-123")
                self.assertEqual(cfg.model, "gemini-3.5-flash-lite")

        hits = self.pipeline.search("MG160MA bearing code and lubricant", top_k=2)
        prompt = self.pipeline.build_qa_prompt("What bearing does MG160MA use?", hits)
        self.assertIn("BM25 RETRIEVED KNOWLEDGE BASE CONTEXT", prompt)
        self.assertIn("What bearing does MG160MA use?", prompt)

        fake_gemini = {
            "candidates": [{"content": {"parts": [{"text": "MG160MA uses 6309.Z.C4 bearings."}]}}],
            "usageMetadata": {"promptTokenCount": 120, "candidatesTokenCount": 12},
        }
        with patch("rag.llm._http_post_json", return_value=fake_gemini):
            resp = generate_response(prompt, GeminiConfig(api_key="k", model="gemini-3.5-flash-lite"))
            self.assertIn("6309.Z.C4", resp.text)
            self.assertEqual(resp.model, "gemini-3.5-flash-lite")

        # Verify automatic fallback when primary model returns transient HTTP 503
        from rag.llm import GeminiAPIError

        def flaky_post(url, payload, headers, timeout_s=45):
            if "gemini-3.5-flash-lite" in url:
                raise GeminiAPIError("HTTP 503 high demand", status_code=503, transient=True)
            return fake_gemini

        with patch("rag.llm._http_post_json", side_effect=flaky_post), patch("rag.llm.time.sleep"):
            resp = generate_response(
                prompt,
                GeminiConfig(
                    api_key="k",
                    model="gemini-3.5-flash-lite",
                    fallback_models=("gemini-3.1-flash-lite",),
                    max_retries_per_model=1,
                ),
            )
            self.assertEqual(resp.model, "gemini-3.1-flash-lite")
            self.assertIn("6309.Z.C4", resp.text)

    def test_api_diagnose_include_llm_chat_sessions_feedback_and_cors(self) -> None:
        from unittest.mock import patch

        from fastapi.middleware.cors import CORSMiddleware

        import rag.api as api_mod
        from rag.llm import GeminiConfig
        from rag.models import ChatRequest, FeedbackRequest

        # 1. Verify CORSMiddleware is registered on the FastAPI app
        middleware_classes = [m.cls for m in api_mod.app.user_middleware]
        self.assertIn(CORSMiddleware, middleware_classes)

        fake_cfg = GeminiConfig(api_key="test-key", model="gemini-3.5-flash-lite")
        fake_gemini = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": (
                                    "Coupling Kit 96579802 [nk80-250_spares_01] is recommended; "
                                    "back pull-out design avoids disturbing suction/discharge pipes."
                                )
                            }
                        ]
                    }
                }
            ],
            "usageMetadata": {"promptTokenCount": 250, "candidatesTokenCount": 35},
        }

        pred = MLPrediction(
            asset_id="P-102",
            motor_model="MG160MA",
            pump_model="NK80-250",
            fault_detected=True,
            fault_type="misalignment",
            confidence=0.82,
            severity_level=3,
            behaviour_state="Abnormal",
            health_index=74.0,
            velocity_rms_mm_s=3.9,
            operating_speed_rpm=1470,
            sensor_evidence=["2X exceeds 1X at motor DE", "High axial vibration"],
        )

        # 2. POST /diagnose with include_llm=True populates ai_explanation
        with patch.object(api_mod, "get_gemini_config", return_value=fake_cfg), patch(
            "rag.llm._http_post_json", return_value=fake_gemini
        ):
            diag = api_mod.diagnose(api_mod.DiagnoseRequest(prediction=pred, include_llm=True))
            self.assertIsNotNone(diag.ai_explanation)
            assert diag.ai_explanation is not None
            self.assertIn("96579802", diag.ai_explanation)
            self.assertEqual(diag.llm_model, "gemini-3.5-flash-lite")

        # 3. Multi-turn POST /chat preserves session_id, active_prediction, and history
        sid = "test-session-p102"
        api_mod._chat_sessions.pop(sid, None)
        try:
            with patch.object(api_mod, "get_gemini_config", return_value=fake_cfg), patch(
                "rag.llm._http_post_json", return_value=fake_gemini
            ):
                turn1 = api_mod.chat(
                    ChatRequest(
                        session_id=sid,
                        message="Do we need to remove the pipes to replace the coupling?",
                        active_prediction=pred,
                        top_k=4,
                    )
                )
                self.assertEqual(turn1.session_id, sid)
                self.assertEqual(turn1.active_asset_id, "P-102")
                self.assertEqual(turn1.active_equipment, ["MG160MA", "NK80-250"])
                self.assertEqual(turn1.history_length, 2)
                self.assertTrue(turn1.citations)
                self.assertIn("96579802", turn1.answer)

                # Turn 2 omits active_prediction and history -> server session memory fills both
                turn2 = api_mod.chat(
                    ChatRequest(
                        session_id=sid,
                        message="We measured 180 deg axial phase shift across the coupling at 1470 rpm and 85% load.",
                        top_k=4,
                    )
                )
                self.assertEqual(turn2.active_asset_id, "P-102")
                self.assertEqual(turn2.history_length, 4)
                self.assertIn("CONVERSATION HISTORY", turn2.llm_prompt)
                self.assertIn("Do we need to remove the pipes", turn2.llm_prompt)
                self.assertIn("ACTIVE ASSET & ML PREDICTION CONTEXT", turn2.llm_prompt)

            session_info = api_mod.get_chat_session(sid)
            self.assertEqual(session_info["active_asset_id"], "P-102")
            self.assertEqual(len(session_info["history"]), 4)

            deleted = api_mod.delete_chat_session(sid)
            self.assertEqual(deleted["status"], "deleted")
        finally:
            api_mod._chat_sessions.pop(sid, None)

        # 4. POST /feedback & GET /feedback persist cleanly and support asset_id filtering
        with tempfile.TemporaryDirectory() as tmp:
            temp_log = Path(tmp) / "feedback_log.jsonl"
            with patch.object(api_mod, "FEEDBACK_LOG_PATH", temp_log):
                r1 = api_mod.submit_feedback(
                    FeedbackRequest(
                        asset_id="P-102",
                        predicted_fault="misalignment",
                        verdict="confirmed",
                        actual_fault="misalignment",
                        severity_level=3,
                        motor_model="MG160MA",
                        pump_model="NK80-250",
                        engineer_notes="Laser alignment showed 0.45 mm parallel offset.",
                        session_id=sid,
                    )
                )
                r2 = api_mod.submit_feedback(
                    FeedbackRequest(
                        asset_id="P-204",
                        predicted_fault="bearing_outer_race",
                        verdict="rejected",
                        actual_fault="sensor_loose_mount",
                        engineer_notes="Magnet sensor was loose on housing.",
                    )
                )
                self.assertTrue(r1.feedback_id)
                self.assertTrue(r2.timestamp_utc)

                all_fb = api_mod.list_feedback(asset_id=None, limit=50)
                self.assertEqual(len(all_fb), 2)
                self.assertEqual(all_fb[0].asset_id, "P-204")  # newest first

                p102_fb = api_mod.list_feedback(asset_id="P-102", limit=50)
                self.assertEqual(len(p102_fb), 1)
                self.assertEqual(p102_fb[0].verdict, "confirmed")

    def test_hybrid_dense_rrf_simhash_reranker_cache_and_ollama(self) -> None:
        import hashlib
        import re
        from unittest.mock import patch

        import numpy as np

        from rag.embedder import OllamaEmbedder, normalize_vectors
        from rag.hybrid import DenseVectorIndex, HybridRetriever, query_signature
        from rag.llm import OllamaConfig, generate_response

        # Deterministic offline stand-in for Ollama bge-m3 (used in unit tests only)
        class _FakeOllamaEmbedder:
            provider = "ollama"
            model = "bge-m3"
            dim = 128

            def embed_documents(self, texts: list[str]) -> np.ndarray:
                out = np.zeros((len(texts), self.dim), dtype=np.float32)
                for i, text in enumerate(texts):
                    for word in re.findall(r"\w+", text.lower()):
                        digest = hashlib.blake2b(word.encode("utf-8"), digest_size=8).digest()
                        bucket = int.from_bytes(digest[:4], "little") % self.dim
                        out[i, bucket] += 1.0 if (digest[4] & 1) else -1.0
                    if not out[i].any():
                        out[i, 0] = 1.0
                return normalize_vectors(out)

            def embed_query(self, text: str) -> np.ndarray:
                return self.embed_documents([text])[0]

        # 1. Build, save, and reload DenseVectorIndex
        embedder = _FakeOllamaEmbedder()
        vec_idx = DenseVectorIndex.build(self.pipeline.index.chunks, embedder)
        self.assertTrue(vec_idx.is_ready)
        self.assertEqual(len(vec_idx.chunk_ids), self.pipeline.index.num_docs)

        with tempfile.TemporaryDirectory() as tmp:
            npz_path = Path(tmp) / "vector_index.npz"
            vec_idx.save(npz_path)
            reloaded = DenseVectorIndex.load(npz_path)
            self.assertEqual(reloaded.dim, 128)
            self.assertEqual(reloaded.chunk_ids, vec_idx.chunk_ids)

        # 2. Dummy cross-encoder reranker that boosts chunks mentioning "96579802"
        class _FakeReranker:
            provider = "http"
            model = "BAAI/bge-reranker-v2-m3"

            def score(self, query: str, documents: list[str]) -> list[float]:
                return [0.99 if "96579802" in d else 0.15 for d in documents]

        hybrid = HybridRetriever(
            self.pipeline.index,
            vector_index=vec_idx,
            embedder=embedder,
            reranker=_FakeReranker(),
            cache_enabled=True,
        )
        self.assertTrue(hybrid.dense_active)

        hits = hybrid.search("NK80-250 coupling spare part", top_k=3, profile="balanced")
        self.assertTrue(hits)
        self.assertEqual(hits[0].chunk.chunk_id, "nk80-250_spares_01")
        self.assertIsNotNone(hits[0].rerank_score)
        self.assertIsNotNone(hits[0].vector_rank)
        self.assertIsNotNone(hits[0].fused_score)
        assert hybrid.last_meta is not None
        self.assertEqual(hybrid.last_meta.mode, "hybrid+rerank")

        # 3. Semantic cache hit on identical query, and NO collision when asset digits differ
        self.assertNotEqual(
            query_signature("NK80-160 bearing spare kit"),
            query_signature("NK80-250 bearing spare kit"),
        )
        hits_cached = hybrid.search("NK80-250 coupling spare part", top_k=3, profile="balanced")
        assert hybrid.last_meta is not None
        self.assertTrue(hybrid.last_meta.cached)
        self.assertEqual(hits_cached[0].chunk.chunk_id, hits[0].chunk.chunk_id)

        # Fast profile skips reranker by design
        fast_hits = hybrid.search("MG160MA bearing code", top_k=3, profile="fast")
        self.assertTrue(fast_hits)
        assert hybrid.last_meta is not None
        self.assertEqual(hybrid.last_meta.reranked, 0)
        self.assertEqual(hybrid.last_meta.mode, "hybrid")

        # 4. Graceful degradation when Ollama embedder fails -> falls back to BM25F
        offline_ollama = OllamaEmbedder(url="http://127.0.0.1:19999", model="bge-m3", dim=128, retries=1)
        degraded_hybrid = HybridRetriever(
            self.pipeline.index,
            vector_index=vec_idx,
            embedder=offline_ollama,
            reranker=None,
        )
        with patch.object(offline_ollama, "embed_query", side_effect=RuntimeError("connection refused")):
            fb_hits = degraded_hybrid.search("NK80-250 coupling kit 96579802", top_k=3)
            self.assertTrue(fb_hits)
            self.assertEqual(fb_hits[0].chunk.chunk_id, "nk80-250_spares_01")
            assert degraded_hybrid.last_meta is not None
            self.assertEqual(degraded_hybrid.last_meta.mode, "bm25_only")
            self.assertIn("vector search unavailable", degraded_hybrid.last_meta.degraded)

        # 5. Ollama native /api/chat adapter passes num_ctx and keep_alive cleanly
        fake_ollama_reply = {
            "message": {"role": "assistant", "content": "MG160MA uses 6309.Z.C4 bearings."},
            "prompt_eval_count": 320,
            "eval_count": 18,
        }
        captured: dict[str, object] = {}

        def _fake_post(url, payload, headers, timeout_s=45):
            captured["url"] = url
            captured["payload"] = payload
            return fake_ollama_reply

        with patch("rag.llm._http_post_json", side_effect=_fake_post):
            ol_resp = generate_response(
                "What bearing does MG160MA use?",
                OllamaConfig(url="http://127.0.0.1:11434", model="gemma4:26b", num_ctx=32768),
            )
            self.assertEqual(ol_resp.provider, "ollama")
            self.assertEqual(ol_resp.model, "gemma4:26b")
            self.assertIn("6309.Z.C4", ol_resp.text)
            self.assertEqual(captured["url"], "http://127.0.0.1:11434/api/chat")
            assert isinstance(captured["payload"], dict)
            self.assertEqual(captured["payload"]["options"]["num_ctx"], 32768)


if __name__ == "__main__":
    unittest.main(verbosity=2)
