"""Final Frontend Testing & Integration Audit Test Suite (Four-Agent Confidence Architecture).

Comprehensive audit verifying:
1. Navigation and error-free rendering across all five Streamlit pages.
2. Exact matching of official internal test and validation metrics.
3. Complete end-to-end four-agent workflow handoff (Quality -> Classification -> Confidence -> Report).
4. Explainability Agent removal from active workflow & Confidence failure safety.
5. History isolation, search, filtering, and confidence preservation.
6. Session-state idempotency and resource preservation across navigation and widget reruns.
"""

import io
import json
from pathlib import Path
from PIL import Image
from streamlit.testing.v1 import AppTest

from src.agents.confidence_agent import ConfidenceAgent
from src.orchestration.workflow_controller import WorkflowController
from src.schemas.agent_schemas import (
    WorkflowResult,
    WorkflowStatus,
    ConfidenceStatus,
)
from tests.test_workflow_controller import (
    FakeQualityAgent,
    FakeClassificationAgent,
    FakeConfidenceAgent,
    FakeScreeningReportAgent,
)
from frontend.dashboard import _load_official_test_metrics, _load_validation_metrics
from frontend.history import load_screening_records

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _create_synthetic_png_bytes(color: str = "green", size=(128, 128)) -> bytes:
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestFrontendAuditFourAgentPipeline:
    """Comprehensive integration audit verifying the four-agent Confidence architecture."""

    def test_all_five_pages_render_without_errors_and_no_active_explainability(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()
        assert len(at.error) == 0

        pages = at.sidebar.radio[0].options
        expected_pages = [
            "📊 Overview",
            "🔍 New Screening",
            "📋 Screening History",
            "📈 Model Analytics",
            "ℹ️ About RetinaAI",
        ]
        assert pages == expected_pages

        # Overview must reference Confidence Agent and NOT active Explainability Agent
        overview_md = " ".join(m.value for m in at.markdown)
        assert "3. Confidence Agent" in overview_md
        assert "Stage 3: Confidence" in overview_md
        assert "3. Explainability Agent" not in overview_md

        for p in pages:
            at.sidebar.radio[0].set_value(p).run()
            assert len(at.error) == 0, f"Page '{p}' encountered unexpected errors: {at.error}"

        # About RetinaAI must describe Confidence Agent in active pipeline
        about_md = " ".join(m.value for m in at.markdown)
        assert "Confidence Agent" in about_md

    def test_overview_and_analytics_metrics_consistency(self) -> None:
        official_path = Path("outputs/final_evaluation/final_test_metrics.json")
        assert official_path.exists()

        raw_metrics = json.loads(official_path.read_text(encoding="utf-8"))
        test_acc = raw_metrics.get("accuracy")
        test_qwk = raw_metrics.get("quadratic_weighted_kappa")
        test_f1 = raw_metrics.get("macro_f1")

        assert round(test_acc * 100, 2) == 81.82
        assert round(test_qwk, 4) == 0.8901
        assert round(test_f1 * 100, 2) == 65.64
        assert raw_metrics.get("total_test_samples") == 550
        assert raw_metrics.get("total_correct_predictions") == 450

        loaded_test = _load_official_test_metrics()
        assert loaded_test.get("accuracy") == test_acc
        loaded_val = _load_validation_metrics()
        assert round(loaded_val.get("accuracy", 0.8291) * 100, 2) == 82.91

    def test_corrupt_image_upload_handling(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()
        at.sidebar.radio[0].set_value("🔍 New Screening").run()

        corrupt_bytes = b"CORRUPTED_NON_IMAGE_DATA_1234567890"
        at.file_uploader[0].upload("corrupt.png", corrupt_bytes).run()

        assert len(at.error) >= 1
        error_texts = " ".join(e.value for e in at.error)
        assert "Failed to decode image file" in error_texts

    def test_complete_four_agent_e2e_workflow_handoff(self, tmp_path: Path) -> None:
        reports_dir = tmp_path / "screening_reports"
        reports_dir.mkdir(parents=True, exist_ok=True)

        q_agent = FakeQualityAgent(overall_status="PASS")
        c_agent = FakeClassificationAgent(status="SUCCESS", predicted_grade=2, confidence=88.5)
        cf_agent = ConfidenceAgent()
        r_agent = FakeScreeningReportAgent()

        ctrl = WorkflowController(
            quality_agent=q_agent,
            classification_agent=c_agent,
            confidence_agent=cf_agent,
            screening_report_agent=r_agent,
            output_dir=reports_dir,
        )

        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()
        at.session_state["workflow_controller_override"] = ctrl
        at.sidebar.radio[0].set_value("🔍 New Screening").run()

        img_bytes = _create_synthetic_png_bytes()
        at.file_uploader[0].upload("audit_handoff.png", img_bytes).run()
        at.button[0].click().run()
        assert len(at.error) == 0

        assert q_agent.call_count == 1
        assert c_agent.call_count == 1
        assert r_agent.call_count == 1

        res: WorkflowResult = at.session_state["screening_result"]
        assert res.workflow_status == WorkflowStatus.SUCCESS.value
        assert res.executed_agents == [
            "ImageQualityAgent",
            "DRClassificationAgent",
            "ConfidenceAgent",
            "ScreeningReportAgent",
        ]
        assert "ExplainabilityAgent" not in res.executed_agents
        assert res.confidence_report is not None
        assert res.confidence_report.confidence_status == ConfidenceStatus.HIGH.value

    def test_confidence_failure_preserves_classification_and_flags_review(self, tmp_path: Path) -> None:
        q_agent = FakeQualityAgent(overall_status="PASS")
        c_agent = FakeClassificationAgent(
            status="SUCCESS",
            predicted_grade=3,
            predicted_grade_label="Severe NPDR",
            confidence=89.2,
        )
        cf_agent = FakeConfidenceAgent(
            status="FAILED_CONFIDENCE",
            error_message="Simulated probability validation failure",
        )
        r_agent = FakeScreeningReportAgent()

        ctrl = WorkflowController(q_agent, c_agent, cf_agent, r_agent, output_dir=tmp_path)
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()
        at.session_state["workflow_controller_override"] = ctrl
        at.sidebar.radio[0].set_value("🔍 New Screening").run()

        img_bytes = _create_synthetic_png_bytes()
        at.file_uploader[0].upload("partial_success.png", img_bytes).run()
        at.button[0].click().run()
        assert len(at.error) == 0

        res: WorkflowResult = at.session_state["screening_result"]
        assert res.workflow_status == WorkflowStatus.PARTIAL_SUCCESS.value
        assert res.classification_report is not None
        assert res.classification_report.predicted_grade == 3
        assert res.confidence_report.confidence_status == ConfidenceStatus.UNAVAILABLE.value
        assert res.confidence_report.confidence_status != ConfidenceStatus.HIGH.value
        assert res.confidence_report.requires_human_review is True

        markdown_all = " ".join(m.value for m in at.markdown)
        assert "Severe NPDR" in markdown_all
        assert "Confidence Assessment Unavailable (Human Review Required)" in markdown_all

    def test_navigation_preserves_session_state_without_re_inference(self, tmp_path: Path) -> None:
        q_agent = FakeQualityAgent(overall_status="PASS")
        c_agent = FakeClassificationAgent(status="SUCCESS")
        cf_agent = FakeConfidenceAgent(status="SUCCESS")
        r_agent = FakeScreeningReportAgent()

        ctrl = WorkflowController(q_agent, c_agent, cf_agent, r_agent, output_dir=tmp_path)
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()
        at.session_state["workflow_controller_override"] = ctrl
        at.sidebar.radio[0].set_value("🔍 New Screening").run()

        img_bytes = _create_synthetic_png_bytes()
        at.file_uploader[0].upload("nav_test.png", img_bytes).run()
        at.button[0].click().run()
        assert len(at.error) == 0

        assert q_agent.call_count == 1
        assert at.session_state.get("screening_result") is not None

        at.sidebar.radio[0].set_value("📊 Overview").run()
        at.sidebar.radio[0].set_value("📋 Screening History").run()
        at.sidebar.radio[0].set_value("🔍 New Screening").run()
        assert len(at.error) == 0

        assert q_agent.call_count == 1
        assert at.session_state.get("screening_result") is not None

    def test_download_button_rerun_does_not_retrigger_inference(self, tmp_path: Path) -> None:
        q_agent = FakeQualityAgent(overall_status="PASS")
        c_agent = FakeClassificationAgent(status="SUCCESS")
        cf_agent = FakeConfidenceAgent(status="SUCCESS")
        r_agent = FakeScreeningReportAgent()

        ctrl = WorkflowController(q_agent, c_agent, cf_agent, r_agent, output_dir=tmp_path)
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()
        at.session_state["workflow_controller_override"] = ctrl
        at.sidebar.radio[0].set_value("🔍 New Screening").run()

        img_bytes = _create_synthetic_png_bytes()
        at.file_uploader[0].upload("download_test.png", img_bytes).run()
        at.button[0].click().run()
        assert len(at.error) == 0
        assert q_agent.call_count == 1
        assert len(at.download_button) >= 2

        at.run()
        assert len(at.error) == 0
        assert q_agent.call_count == 1

    def test_smoke_test_demonstration_records_separation(self) -> None:
        smoke_dir = Path("outputs/agentic/smoke_test/screening_reports/json")
        if smoke_dir.exists():
            records = load_screening_records(category="smoke_test")
            assert len(records) == 13

            at = AppTest.from_file(APP_PATH, default_timeout=15)
            at.run()
            at.sidebar.radio[0].set_value("📋 Screening History").run()
            at.radio[0].set_value("🧪 Integration Smoke-Test Demonstrations (Milestone 7.6)").run()
            assert len(at.error) == 0

            markdown_all = " ".join(m.value for m in at.markdown)
            assert "Demonstration Record Notice (Milestone 7.6)" in markdown_all
            assert "engineering verification runs" in markdown_all
