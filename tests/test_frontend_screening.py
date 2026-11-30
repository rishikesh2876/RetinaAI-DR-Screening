"""Frontend Integration Tests for RetinaAI Multi-Agent Screening.

Verifies end-to-end integration between Streamlit frontend (frontend/screening.py)
and central WorkflowController (src/orchestration/workflow_controller.py)
across the active four-agent pipeline (Quality, Classification, Confidence, Reporting).
"""

import io
from pathlib import Path
from typing import Optional
from PIL import Image
import pytest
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
from frontend.screening import get_workflow_controller


APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _create_synthetic_image_bytes(format: str = "PNG", size=(128, 128), color="green") -> bytes:
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format=format)
    return buf.getvalue()


def _setup_app_on_screening_page(controller: Optional[WorkflowController] = None) -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    if controller is not None:
        at.session_state["workflow_controller_override"] = controller
    at.sidebar.radio[0].set_value("🔍 New Screening").run()
    return at


class TestFrontendScreeningIntegration:
    """Integration test suite verifying live frontend multi-agent screening workflow."""

    def test_screening_page_initial_render(self) -> None:
        at = _setup_app_on_screening_page()
        assert len(at.error) == 0, f"Encountered unexpected Streamlit errors: {at.error}"
        assert len(at.file_uploader) >= 1
        assert len(at.button) >= 2
        exec_btn = at.button[0]
        assert exec_btn.proto.disabled is True
        assert at.session_state.get("screening_result") is None

    def test_screening_successful_execution_and_ui_elements(self, tmp_path: Path) -> None:
        q_agent = FakeQualityAgent(overall_status="PASS", continue_automated_grading=True)
        c_agent = FakeClassificationAgent(
            status="SUCCESS",
            predicted_grade=2,
            predicted_grade_label="Moderate NPDR",
            confidence=88.50,
        )
        cf_agent = ConfidenceAgent()
        r_agent = FakeScreeningReportAgent()

        ctrl = WorkflowController(
            quality_agent=q_agent,
            classification_agent=c_agent,
            confidence_agent=cf_agent,
            screening_report_agent=r_agent,
            output_dir=tmp_path,
        )

        at = _setup_app_on_screening_page(controller=ctrl)
        img_bytes = _create_synthetic_image_bytes(format="PNG")

        at.file_uploader[0].upload("sample_retina_01.png", img_bytes).run()
        assert len(at.error) == 0

        at.button[0].click().run()
        assert len(at.error) == 0

        res: WorkflowResult = at.session_state.get("screening_result")
        assert res is not None
        assert res.workflow_status == WorkflowStatus.SUCCESS.value
        assert res.image_id == "sample_retina_01"
        assert res.executed_agents == [
            "ImageQualityAgent",
            "DRClassificationAgent",
            "ConfidenceAgent",
            "ScreeningReportAgent",
        ]

        assert q_agent.call_count == 1
        assert c_agent.call_count == 1
        assert r_agent.call_count == 1

        assert len(at.download_button) >= 2
        download_labels = [b.proto.label for b in at.download_button]
        assert any("Download JSON" in label for label in download_labels)
        assert any("Download Markdown" in label for label in download_labels)

    def test_quality_rejection_blocks_downstream_grading(self, tmp_path: Path) -> None:
        q_agent = FakeQualityAgent(
            overall_status="REJECT",
            continue_automated_grading=False,
            rejection_reason="Excessive blur detected (variance=2.12 < threshold 5.0)",
        )
        c_agent = FakeClassificationAgent()
        cf_agent = FakeConfidenceAgent()
        r_agent = FakeScreeningReportAgent()

        ctrl = WorkflowController(q_agent, c_agent, cf_agent, r_agent, output_dir=tmp_path)
        at = _setup_app_on_screening_page(controller=ctrl)
        img_bytes = _create_synthetic_image_bytes(format="PNG")

        at.file_uploader[0].upload("blurry_fundus.png", img_bytes).run()
        at.button[0].click().run()
        assert len(at.error) == 0

        res: WorkflowResult = at.session_state.get("screening_result")
        assert res is not None
        assert res.workflow_status == WorkflowStatus.IMAGE_REJECTED.value

        assert q_agent.call_count == 1
        assert c_agent.call_count == 0
        assert cf_agent.call_count == 0
        assert r_agent.call_count == 1

        markdown_texts = " ".join(m.value for m in at.markdown)
        assert "Excessive blur" in markdown_texts or "REJECT" in markdown_texts

    def test_borderline_quality_warnings_propagation(self, tmp_path: Path) -> None:
        warning_text = "Borderline blur detected (variance=18.5). Caution advised during review."
        q_agent = FakeQualityAgent(
            overall_status="BORDERLINE",
            continue_automated_grading=True,
            quality_warnings=[warning_text],
        )
        c_agent = FakeClassificationAgent(status="SUCCESS")
        cf_agent = ConfidenceAgent()
        r_agent = FakeScreeningReportAgent()

        ctrl = WorkflowController(q_agent, c_agent, cf_agent, r_agent, output_dir=tmp_path)
        at = _setup_app_on_screening_page(controller=ctrl)
        img_bytes = _create_synthetic_image_bytes(format="PNG")

        at.file_uploader[0].upload("borderline_fundus.png", img_bytes).run()
        at.button[0].click().run()
        assert len(at.error) == 0

        res: WorkflowResult = at.session_state.get("screening_result")
        assert res is not None
        assert res.workflow_status == WorkflowStatus.SUCCESS_WITH_WARNINGS.value
        assert warning_text in res.warnings
        assert c_agent.call_count == 1

    def test_classification_failure_handling(self, tmp_path: Path) -> None:
        q_agent = FakeQualityAgent(overall_status="PASS", continue_automated_grading=True)
        c_agent = FakeClassificationAgent(
            status="FAILED_CLASSIFICATION",
            error_message="Simulated ViT forward pass NaN exception",
        )
        cf_agent = FakeConfidenceAgent()
        r_agent = FakeScreeningReportAgent()

        ctrl = WorkflowController(q_agent, c_agent, cf_agent, r_agent, output_dir=tmp_path)
        at = _setup_app_on_screening_page(controller=ctrl)
        img_bytes = _create_synthetic_image_bytes(format="PNG")

        at.file_uploader[0].upload("classify_fail.png", img_bytes).run()
        at.button[0].click().run()
        assert len(at.error) == 0

        res: WorkflowResult = at.session_state.get("screening_result")
        assert res is not None
        assert res.workflow_status == WorkflowStatus.CLASSIFICATION_FAILED.value
        assert cf_agent.call_count == 0

    def test_confidence_failure_partial_success(self, tmp_path: Path) -> None:
        q_agent = FakeQualityAgent(overall_status="PASS", continue_automated_grading=True)
        c_agent = FakeClassificationAgent(
            status="SUCCESS",
            predicted_grade=1,
            predicted_grade_label="Mild NPDR",
            confidence=92.1,
        )
        cf_agent = FakeConfidenceAgent(
            status="FAILED_CONFIDENCE",
            error_message="Simulated probability validation error",
        )
        r_agent = FakeScreeningReportAgent()

        ctrl = WorkflowController(q_agent, c_agent, cf_agent, r_agent, output_dir=tmp_path)
        at = _setup_app_on_screening_page(controller=ctrl)
        img_bytes = _create_synthetic_image_bytes(format="PNG")

        at.file_uploader[0].upload("cf_fail.png", img_bytes).run()
        at.button[0].click().run()
        assert len(at.error) == 0

        res: WorkflowResult = at.session_state.get("screening_result")
        assert res is not None
        assert res.workflow_status == WorkflowStatus.PARTIAL_SUCCESS.value
        assert res.classification_report is not None
        assert res.classification_report.predicted_grade == 1
        assert res.confidence_report.confidence_status == ConfidenceStatus.UNAVAILABLE.value
        assert res.confidence_report.requires_human_review is True

    def test_report_persistence_failure_handling(self, tmp_path: Path) -> None:
        q_agent = FakeQualityAgent(overall_status="PASS", continue_automated_grading=True)
        c_agent = FakeClassificationAgent(status="SUCCESS")
        cf_agent = ConfidenceAgent()
        r_agent = FakeScreeningReportAgent(
            simulate_persistence_failure=True,
            persistence_error_message="Simulated disk write permission denied",
        )

        ctrl = WorkflowController(q_agent, c_agent, cf_agent, r_agent, output_dir=tmp_path)
        at = _setup_app_on_screening_page(controller=ctrl)
        img_bytes = _create_synthetic_image_bytes(format="PNG")

        at.file_uploader[0].upload("persist_fail.png", img_bytes).run()
        at.button[0].click().run()
        assert len(at.error) == 0

        res: WorkflowResult = at.session_state.get("screening_result")
        assert res is not None
        assert res.workflow_status == WorkflowStatus.REPORT_GENERATION_FAILED.value

    def test_session_state_rerun_idempotency(self, tmp_path: Path) -> None:
        q_agent = FakeQualityAgent(overall_status="PASS", continue_automated_grading=True)
        c_agent = FakeClassificationAgent(status="SUCCESS")
        cf_agent = FakeConfidenceAgent()
        r_agent = FakeScreeningReportAgent()

        ctrl = WorkflowController(q_agent, c_agent, cf_agent, r_agent, output_dir=tmp_path)
        at = _setup_app_on_screening_page(controller=ctrl)
        img_bytes = _create_synthetic_image_bytes(format="PNG")

        at.file_uploader[0].upload("idempotent.png", img_bytes).run()
        at.button[0].click().run()
        assert len(at.error) == 0

        assert q_agent.call_count == 1
        assert c_agent.call_count == 1
        assert cf_agent.call_count == 1

        at.run()
        assert len(at.error) == 0
        assert q_agent.call_count == 1
        assert c_agent.call_count == 1
        assert cf_agent.call_count == 1
        assert at.session_state.get("screening_result") is not None

    def test_reset_button_clears_session_state(self, tmp_path: Path) -> None:
        ctrl = WorkflowController(
            FakeQualityAgent(), FakeClassificationAgent(), FakeConfidenceAgent(), FakeScreeningReportAgent(),
            output_dir=tmp_path,
        )
        at = _setup_app_on_screening_page(controller=ctrl)
        img_bytes = _create_synthetic_image_bytes(format="PNG")

        at.file_uploader[0].upload("to_be_reset.png", img_bytes).run()
        at.button[0].click().run()
        assert at.session_state.get("screening_result") is not None

        at.button[1].click().run()
        assert at.session_state.get("screening_result") is None

    def test_custom_patient_identifier(self, tmp_path: Path) -> None:
        ctrl = WorkflowController(
            FakeQualityAgent(), FakeClassificationAgent(), FakeConfidenceAgent(), FakeScreeningReportAgent(),
            output_dir=tmp_path,
        )
        at = _setup_app_on_screening_page(controller=ctrl)
        img_bytes = _create_synthetic_image_bytes(format="PNG")

        at.file_uploader[0].upload("fundus.png", img_bytes).run()
        at.text_input[0].set_value("PATIENT_2026_STAGE9").run()
        at.button[0].click().run()
        assert len(at.error) == 0

        res: WorkflowResult = at.session_state.get("screening_result")
        assert res is not None
        assert res.image_id == "PATIENT_2026_STAGE9"

    def test_tiff_image_support(self, tmp_path: Path) -> None:
        ctrl = WorkflowController(
            FakeQualityAgent(), FakeClassificationAgent(), FakeConfidenceAgent(), FakeScreeningReportAgent(),
            output_dir=tmp_path,
        )
        at = _setup_app_on_screening_page(controller=ctrl)
        tiff_bytes = _create_synthetic_image_bytes(format="TIFF")

        at.file_uploader[0].upload("retina_scan.tiff", tiff_bytes).run()
        at.button[0].click().run()
        assert len(at.error) == 0

        res: WorkflowResult = at.session_state.get("screening_result")
        assert res is not None
        assert res.workflow_status == WorkflowStatus.SUCCESS.value

    def test_controller_injection_precedence(self) -> None:
        dummy_ctrl = object()
        assert get_workflow_controller(override_controller=dummy_ctrl) is dummy_ctrl


class TestScreeningDashboardVisualizations:
    """Dedicated tests for screening results visualization and Confidence UI presentation."""

    def test_screening_summary_dashboard_and_pipeline_stepper(self, tmp_path: Path) -> None:
        q_agent = FakeQualityAgent(overall_status="PASS")
        c_agent = FakeClassificationAgent(status="SUCCESS", predicted_grade=2, confidence=88.5)
        cf_agent = ConfidenceAgent()
        r_agent = FakeScreeningReportAgent()

        ctrl = WorkflowController(q_agent, c_agent, cf_agent, r_agent, output_dir=tmp_path)
        at = _setup_app_on_screening_page(controller=ctrl)
        img_bytes = _create_synthetic_image_bytes()

        at.file_uploader[0].upload("retina_summary_test.png", img_bytes).run()
        at.button[0].click().run()
        assert len(at.error) == 0

        markdown_all = " ".join(m.value for m in at.markdown)
        assert "Screening Executive Summary" in markdown_all
        assert "Quality Stage" in markdown_all
        assert "Classification Stage" in markdown_all
        assert "Confidence Stage" in markdown_all
        assert "Report Generation" in markdown_all

        assert "Stage 1: Image Quality Agent" in markdown_all
        assert "Stage 2: DR Classification Agent" in markdown_all
        assert "Stage 3: Confidence Agent" in markdown_all
        assert "Stage 4: Screening Report Agent" in markdown_all
        assert "Explainability Agent" not in markdown_all

    def test_low_confidence_human_review_banner_rendered(self, tmp_path: Path) -> None:
        """Verifies LOW confidence predictions clearly render HUMAN REVIEW REQUIRED and review reason."""
        q_agent = FakeQualityAgent(overall_status="PASS")
        c_agent = FakeClassificationAgent(
            status="SUCCESS",
            predicted_grade=2,
            confidence=54.0,
            class_probabilities={"0": 0.05, "1": 0.36, "2": 0.54, "3": 0.03, "4": 0.02},
        )
        cf_agent = ConfidenceAgent()
        r_agent = FakeScreeningReportAgent()

        ctrl = WorkflowController(q_agent, c_agent, cf_agent, r_agent, output_dir=tmp_path)
        at = _setup_app_on_screening_page(controller=ctrl)
        img_bytes = _create_synthetic_image_bytes()

        at.file_uploader[0].upload("low_conf_retina.png", img_bytes).run()
        at.button[0].click().run()
        assert len(at.error) == 0

        markdown_all = " ".join(m.value for m in at.markdown)
        assert "LOW CONFIDENCE" in markdown_all
        assert "HUMAN REVIEW REQUIRED" in markdown_all
        assert "54.00%" in markdown_all
        assert "36.00%" in markdown_all
        assert "18.00%" in markdown_all
        assert "Flagged for human review" in markdown_all

    def test_moderate_confidence_uncertainty_banner_rendered(self, tmp_path: Path) -> None:
        """Verifies MODERATE confidence clearly displays uncertainty warning without human review flag."""
        q_agent = FakeQualityAgent(overall_status="PASS")
        c_agent = FakeClassificationAgent(
            status="SUCCESS",
            predicted_grade=2,
            confidence=75.0,
            class_probabilities={"0": 0.03, "1": 0.18, "2": 0.75, "3": 0.02, "4": 0.02},
        )
        cf_agent = ConfidenceAgent()
        r_agent = FakeScreeningReportAgent()

        ctrl = WorkflowController(q_agent, c_agent, cf_agent, r_agent, output_dir=tmp_path)
        at = _setup_app_on_screening_page(controller=ctrl)
        img_bytes = _create_synthetic_image_bytes()

        at.file_uploader[0].upload("mod_conf_retina.png", img_bytes).run()
        at.button[0].click().run()
        assert len(at.error) == 0

        markdown_all = " ".join(m.value for m in at.markdown)
        assert "MODERATE CONFIDENCE" in markdown_all
        assert "Moderate Confidence Uncertainty" in markdown_all
        assert "NO REVIEW FLAG" in markdown_all

    def test_sequential_pipeline_stepper_skipped_agents_not_successful(self, tmp_path: Path) -> None:
        q_agent = FakeQualityAgent(
            overall_status="REJECT",
            continue_automated_grading=False,
            rejection_reason="Excessive blur",
        )
        ctrl = WorkflowController(
            q_agent, FakeClassificationAgent(), FakeConfidenceAgent(), FakeScreeningReportAgent(),
            output_dir=tmp_path,
        )
        at = _setup_app_on_screening_page(controller=ctrl)
        img_bytes = _create_synthetic_image_bytes()

        at.file_uploader[0].upload("rejected_pipeline.png", img_bytes).run()
        at.button[0].click().run()
        assert len(at.error) == 0

        res = at.session_state["screening_result"]
        assert "DRClassificationAgent" in res.skipped_agents
        assert "ConfidenceAgent" in res.skipped_agents

    def test_image_quality_and_classification_disclaimers_rendered(self, tmp_path: Path) -> None:
        ctrl = WorkflowController(
            FakeQualityAgent(overall_status="PASS"),
            FakeClassificationAgent(
                status="SUCCESS",
                predicted_grade=1,
                confidence=91.2,
                class_probabilities={"0": 0.02, "1": 0.912, "2": 0.03, "3": 0.02, "4": 0.018},
            ),
            ConfidenceAgent(),
            FakeScreeningReportAgent(),
            output_dir=tmp_path,
        )
        at = _setup_app_on_screening_page(controller=ctrl)
        img_bytes = _create_synthetic_image_bytes()

        at.file_uploader[0].upload("disclaimer_test.png", img_bytes).run()
        at.button[0].click().run()
        assert len(at.error) == 0

        markdown_all = " ".join(m.value for m in at.markdown)
        assert "not clinical ophthalmic gradability" in markdown_all
        assert "Model confidence is an uncalibrated softmax score" in markdown_all
        assert "Confidence Limitation:" in markdown_all
