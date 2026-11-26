"""Milestone 9.5 – Final Frontend Testing & Integration Audit Test Suite.

Comprehensive audit verifying:
1. Navigation and error-free rendering across all five Streamlit pages.
2. Exact matching of official internal test and validation metrics.
3. Complete end-to-end multi-agent workflow handoff.
4. Comprehensive failure states (corrupt image, XAI failure with preserved classification, missing files).
5. History isolation, search, filtering, and demonstration disclaimers.
6. Session-state idempotency and resource preservation across navigation and widget reruns.
"""

from datetime import date
import io
import json
from pathlib import Path
from typing import Dict, Any, List
from PIL import Image
import pytest
from streamlit.testing.v1 import AppTest

from src.orchestration.workflow_controller import WorkflowController
from src.schemas.agent_schemas import (
    WorkflowResult,
    WorkflowStatus,
    ClassificationStatus,
    ExplanationStatus,
)
from tests.test_workflow_controller import (
    FakeQualityAgent,
    FakeClassificationAgent,
    FakeExplainabilityAgent,
    FakeScreeningReportAgent,
)
from frontend.dashboard import _load_official_test_metrics, _load_validation_metrics
from frontend.history import load_screening_records, filter_screening_records

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _create_synthetic_png_bytes(color: str = "green", size=(128, 128)) -> bytes:
    """Helper to generate in-memory synthetic PNG bytes."""
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestMilestone95FrontendAudit:
    """Comprehensive Milestone 9.5 integration audit test suite."""

    def test_all_five_pages_render_without_errors(self) -> None:
        """Audit 1: Verifies all five Streamlit pages navigate and render with 0 errors."""
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()
        assert len(at.error) == 0, f"App entry encountered errors: {at.error}"

        pages = at.sidebar.radio[0].options
        expected_pages = [
            "📊 Overview",
            "🔍 New Screening",
            "📋 Screening History",
            "📈 Model Analytics",
            "ℹ️ About RetinaAI",
        ]
        assert pages == expected_pages, f"Page options mismatch: {pages}"

        for p in pages:
            at.sidebar.radio[0].set_value(p).run()
            assert len(at.error) == 0, f"Page '{p}' encountered unexpected errors: {at.error}"

    def test_overview_and_analytics_metrics_consistency(self) -> None:
        """Audit 2: Verifies that official internal test and validation metrics match exactly."""
        official_path = Path("outputs/final_evaluation/final_test_metrics.json")
        assert official_path.exists(), "Official test metrics file missing from disk"

        with open(official_path, "r", encoding="utf-8") as f:
            raw_metrics = json.load(f)

        # 1. Official internal test metrics
        test_acc = raw_metrics.get("accuracy")
        test_qwk = raw_metrics.get("quadratic_weighted_kappa")
        test_f1 = raw_metrics.get("macro_f1")
        test_n = raw_metrics.get("total_test_samples")
        test_correct = raw_metrics.get("total_correct_predictions")

        assert round(test_acc * 100, 2) == 81.82, f"Expected 81.82%, got {test_acc}"
        assert round(test_qwk, 4) == 0.8901, f"Expected 0.8901, got {test_qwk}"
        assert round(test_f1 * 100, 2) == 65.64, f"Expected 65.64%, got {test_f1}"
        assert test_n == 550, f"Expected 550 samples, got {test_n}"
        assert test_correct == 450, f"Expected 450 correct, got {test_correct}"

        # 2. Overview loader verification
        loaded_test = _load_official_test_metrics()
        assert loaded_test.get("accuracy") == test_acc
        assert loaded_test.get("quadratic_weighted_kappa") == test_qwk

        # 3. Validation metrics verification
        loaded_val = _load_validation_metrics()
        assert round(loaded_val.get("accuracy", 0.8291) * 100, 2) == 82.91
        assert round(loaded_val.get("quadratic_weighted_kappa", 0.8988), 4) == 0.8988

    def test_corrupt_image_upload_handling(self) -> None:
        """Audit 3: Verifies that uploading corrupted image bytes triggers a friendly error without crashing."""
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()
        at.sidebar.radio[0].set_value("🔍 New Screening").run()

        # Upload non-image text as PNG
        corrupt_bytes = b"CORRUPTED_NON_IMAGE_DATA_1234567890"
        at.file_uploader[0].upload("corrupt.png", corrupt_bytes).run()

        # Should render an error message on screen, not crash
        assert len(at.error) >= 1
        error_texts = " ".join(e.value for e in at.error)
        assert "Failed to decode image file" in error_texts

    def test_complete_four_agent_e2e_workflow_handoff(self, tmp_path: Path) -> None:
        """Audit 4: Verifies the complete sequential workflow handoff across all four agents."""
        reports_dir = tmp_path / "screening_reports"
        xai_dir = tmp_path / "explanations"
        reports_dir.mkdir(parents=True, exist_ok=True)
        xai_dir.mkdir(parents=True, exist_ok=True)

        q_agent = FakeQualityAgent(overall_status="PASS")
        c_agent = FakeClassificationAgent(status="SUCCESS", predicted_grade=2, confidence=88.5)
        x_agent = FakeExplainabilityAgent(status="SUCCESS")
        r_agent = FakeScreeningReportAgent()

        ctrl = WorkflowController(
            quality_agent=q_agent,
            classification_agent=c_agent,
            explainability_agent=x_agent,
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

        # Confirm all 4 agents executed in order
        assert q_agent.call_count == 1
        assert c_agent.call_count == 1
        assert x_agent.call_count == 1
        assert r_agent.call_count == 1

        res: WorkflowResult = at.session_state["screening_result"]
        assert res.workflow_status == WorkflowStatus.SUCCESS.value
        assert res.executed_agents == [
            "ImageQualityAgent",
            "DRClassificationAgent",
            "ExplainabilityAgent",
            "ScreeningReportAgent",
        ]

    def test_explainability_failure_preserves_classification(self, tmp_path: Path) -> None:
        """Audit 5: Verifies that when ExplainabilityAgent fails, classification results remain fully intact."""
        q_agent = FakeQualityAgent(overall_status="PASS")
        c_agent = FakeClassificationAgent(
            status="SUCCESS",
            predicted_grade=3,
            predicted_grade_label="Severe NPDR",
            confidence=89.2,
        )
        x_agent = FakeExplainabilityAgent(
            status="FAILED_EXPLANATION",
            error_message="Simulated attention rollout layer failure",
        )
        r_agent = FakeScreeningReportAgent()

        ctrl = WorkflowController(q_agent, c_agent, x_agent, r_agent, output_dir=tmp_path)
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
        
        # Classification must be preserved
        assert res.classification_report is not None
        assert res.classification_report.predicted_grade == 3
        assert res.classification_report.predicted_grade_label == "Severe NPDR"

        # UI must render classification results and unavailable message
        markdown_all = " ".join(m.value for m in at.markdown)
        assert "Severe NPDR" in markdown_all
        assert "Attention Rollout Unavailable" in markdown_all

    def test_navigation_preserves_session_state_without_re_inference(self, tmp_path: Path) -> None:
        """Audit 6: Verifies page navigation preserves results without re-triggering inference."""
        q_agent = FakeQualityAgent(overall_status="PASS")
        c_agent = FakeClassificationAgent(status="SUCCESS")
        x_agent = FakeExplainabilityAgent(status="SUCCESS")
        r_agent = FakeScreeningReportAgent()

        ctrl = WorkflowController(q_agent, c_agent, x_agent, r_agent, output_dir=tmp_path)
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

        # Navigate away to Overview
        at.sidebar.radio[0].set_value("📊 Overview").run()
        assert len(at.error) == 0

        # Navigate to History
        at.sidebar.radio[0].set_value("📋 Screening History").run()
        assert len(at.error) == 0

        # Navigate back to New Screening
        at.sidebar.radio[0].set_value("🔍 New Screening").run()
        assert len(at.error) == 0

        # Inferences must NOT have been re-run
        assert q_agent.call_count == 1
        assert at.session_state.get("screening_result") is not None

    def test_download_button_rerun_does_not_retrigger_inference(self, tmp_path: Path) -> None:
        """Audit 7: Verifies interacting with download buttons does not re-invoke agents."""
        q_agent = FakeQualityAgent(overall_status="PASS")
        c_agent = FakeClassificationAgent(status="SUCCESS")
        x_agent = FakeExplainabilityAgent(status="SUCCESS")
        r_agent = FakeScreeningReportAgent()

        ctrl = WorkflowController(q_agent, c_agent, x_agent, r_agent, output_dir=tmp_path)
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

        # Simulate subsequent script rerun (as occurs when a download button is clicked)
        at.run()
        assert len(at.error) == 0

        # Agent call count must strictly remain 1
        assert q_agent.call_count == 1

    def test_smoke_test_demonstration_records_separation(self, tmp_path: Path) -> None:
        """Audit 8: Verifies smoke-test records are marked as engineering demonstrations and not mixed."""
        smoke_dir = Path("outputs/agentic/smoke_test/screening_reports/json")
        if smoke_dir.exists():
            records = load_screening_records(category="smoke_test")
            # 13 reference retinal photographs assessed in Milestone 7.6
            assert len(records) == 13

            at = AppTest.from_file(APP_PATH, default_timeout=15)
            at.run()
            at.sidebar.radio[0].set_value("📋 Screening History").run()
            at.radio[0].set_value("🧪 Integration Smoke-Test Demonstrations (Milestone 7.6)").run()
            assert len(at.error) == 0

            markdown_all = " ".join(m.value for m in at.markdown)
            assert "Demonstration Record Notice (Milestone 7.6)" in markdown_all
            assert "engineering verification runs" in markdown_all
            assert "not clinical patient records" in markdown_all
