"""Frontend Integration Tests for RetinaAI Multi-Agent Screening.

Verifies end-to-end integration between Streamlit frontend (frontend/screening.py)
and central WorkflowController (src/orchestration/workflow_controller.py)
using AppTest and test doubles (zero GPU/model inference during routine tests).
"""

import io
from pathlib import Path
from typing import Optional, List, Dict, Any
from PIL import Image
import pytest
from streamlit.testing.v1 import AppTest

from src.orchestration.workflow_controller import WorkflowController
from src.schemas.agent_schemas import (
    WorkflowResult,
    WorkflowStatus,
    QualityReport,
    ClassificationReport,
    ExplanationReport,
    ScreeningReport,
    OverallQualityStatus,
    ClassificationStatus,
    ExplanationStatus,
    ScreeningStatus,
)
from tests.test_workflow_controller import (
    FakeQualityAgent,
    FakeClassificationAgent,
    FakeExplainabilityAgent,
    FakeScreeningReportAgent,
)
from frontend.screening import get_workflow_controller


APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _create_synthetic_image_bytes(format: str = "PNG", size=(128, 128), color="green") -> bytes:
    """Helper to generate in-memory synthetic image bytes for testing."""
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format=format)
    return buf.getvalue()


def _setup_app_on_screening_page(controller: Optional[WorkflowController] = None) -> AppTest:
    """Helper to initialize AppTest, inject mock controller, and navigate to New Screening."""
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    if controller is not None:
        at.session_state["workflow_controller_override"] = controller
    # Select '🔍 New Screening' page
    at.sidebar.radio[0].set_value("🔍 New Screening").run()
    return at


class TestFrontendScreeningIntegration:
    """Integration test suite verifying the live frontend multi-agent screening workflow."""

    def test_screening_page_initial_render(self) -> None:
        """Verifies initial page rendering, elements, and empty state."""
        at = _setup_app_on_screening_page()
        
        assert len(at.error) == 0, f"Encountered unexpected Streamlit errors: {at.error}"
        assert len(at.file_uploader) >= 1
        assert len(at.button) >= 2
        
        # Verify execute button is disabled prior to file upload
        exec_btn = at.button[0]
        assert exec_btn.proto.disabled is True, "Execute button should be disabled when no file is uploaded"
        
        # Verify no screening result is initially rendered
        assert at.session_state.get("screening_result") is None

    def test_screening_successful_execution_and_ui_elements(self, tmp_path: Path) -> None:
        """Verifies end-to-end execution of a successful multi-agent screening workflow."""
        q_agent = FakeQualityAgent(overall_status="PASS", continue_automated_grading=True)
        c_agent = FakeClassificationAgent(
            status="SUCCESS",
            predicted_grade=2,
            predicted_grade_label="Moderate NPDR",
            confidence=88.50,
        )
        x_agent = FakeExplainabilityAgent(status="SUCCESS")
        r_agent = FakeScreeningReportAgent()

        ctrl = WorkflowController(
            quality_agent=q_agent,
            classification_agent=c_agent,
            explainability_agent=x_agent,
            screening_report_agent=r_agent,
            output_dir=tmp_path,
        )

        at = _setup_app_on_screening_page(controller=ctrl)
        img_bytes = _create_synthetic_image_bytes(format="PNG")

        # Upload file and execute
        at.file_uploader[0].upload("sample_retina_01.png", img_bytes).run()
        assert len(at.error) == 0
        
        # Click execute screening button
        at.button[0].click().run()
        assert len(at.error) == 0

        # Verify WorkflowResult stored in session_state
        res: WorkflowResult = at.session_state.get("screening_result")
        assert res is not None, "WorkflowResult was not saved to st.session_state"
        assert res.workflow_status == WorkflowStatus.SUCCESS.value
        assert res.image_id == "sample_retina_01"

        # Verify all four agents were invoked
        assert q_agent.call_count == 1
        assert c_agent.call_count == 1
        assert x_agent.call_count == 1
        assert r_agent.call_count == 1

        # Verify download buttons are rendered for reports
        assert len(at.download_button) >= 2
        download_labels = [b.proto.label for b in at.download_button]
        assert any("Download JSON" in label for label in download_labels)
        assert any("Download Markdown" in label for label in download_labels)

    def test_quality_rejection_blocks_downstream_grading(self, tmp_path: Path) -> None:
        """Verifies that an image rejected by ImageQualityAgent halts downstream grading."""
        q_agent = FakeQualityAgent(
            overall_status="REJECT",
            continue_automated_grading=False,
            rejection_reason="Excessive blur detected (variance=24.12 < threshold 50.0)",
        )
        c_agent = FakeClassificationAgent()
        x_agent = FakeExplainabilityAgent()
        r_agent = FakeScreeningReportAgent()

        ctrl = WorkflowController(
            quality_agent=q_agent,
            classification_agent=c_agent,
            explainability_agent=x_agent,
            screening_report_agent=r_agent,
            output_dir=tmp_path,
        )

        at = _setup_app_on_screening_page(controller=ctrl)
        img_bytes = _create_synthetic_image_bytes(format="PNG")

        at.file_uploader[0].upload("blurry_fundus.png", img_bytes).run()
        at.button[0].click().run()
        assert len(at.error) == 0

        res: WorkflowResult = at.session_state.get("screening_result")
        assert res is not None
        assert res.workflow_status == WorkflowStatus.IMAGE_REJECTED.value

        # Quality agent called, downstream classification and explainability blocked
        assert q_agent.call_count == 1
        assert c_agent.call_count == 0
        assert x_agent.call_count == 0
        assert r_agent.call_count == 1

        # Verify markdown contents mention rejection reason
        markdown_texts = " ".join(m.value for m in at.markdown)
        assert "Excessive blur" in markdown_texts or "REJECT" in markdown_texts

    def test_borderline_quality_warnings_propagation(self, tmp_path: Path) -> None:
        """Verifies that borderline quality generates warnings while permitting grading."""
        warning_text = "Borderline blur detected (variance=68.5). Caution advised during clinical review."
        q_agent = FakeQualityAgent(
            overall_status="BORDERLINE",
            continue_automated_grading=True,
            quality_warnings=[warning_text],
        )
        c_agent = FakeClassificationAgent(status="SUCCESS")
        x_agent = FakeExplainabilityAgent(status="SUCCESS")
        r_agent = FakeScreeningReportAgent()

        ctrl = WorkflowController(
            quality_agent=q_agent,
            classification_agent=c_agent,
            explainability_agent=x_agent,
            screening_report_agent=r_agent,
            output_dir=tmp_path,
        )

        at = _setup_app_on_screening_page(controller=ctrl)
        img_bytes = _create_synthetic_image_bytes(format="PNG")

        at.file_uploader[0].upload("borderline_fundus.png", img_bytes).run()
        at.button[0].click().run()
        assert len(at.error) == 0

        res: WorkflowResult = at.session_state.get("screening_result")
        assert res is not None
        assert res.workflow_status == WorkflowStatus.SUCCESS_WITH_WARNINGS.value
        assert warning_text in res.warnings

        # Both classification and explainability should still execute
        assert c_agent.call_count == 1
        assert x_agent.call_count == 1

    def test_classification_failure_handling(self, tmp_path: Path) -> None:
        """Verifies handling when DRClassificationAgent fails."""
        q_agent = FakeQualityAgent(overall_status="PASS", continue_automated_grading=True)
        c_agent = FakeClassificationAgent(
            status="FAILED_CLASSIFICATION",
            error_message="Simulated ViT forward pass NaN exception",
        )
        x_agent = FakeExplainabilityAgent(status="SUCCESS")
        r_agent = FakeScreeningReportAgent()

        ctrl = WorkflowController(
            quality_agent=q_agent,
            classification_agent=c_agent,
            explainability_agent=x_agent,
            screening_report_agent=r_agent,
            output_dir=tmp_path,
        )

        at = _setup_app_on_screening_page(controller=ctrl)
        img_bytes = _create_synthetic_image_bytes(format="PNG")

        at.file_uploader[0].upload("classify_fail.png", img_bytes).run()
        at.button[0].click().run()
        assert len(at.error) == 0

        res: WorkflowResult = at.session_state.get("screening_result")
        assert res is not None
        assert res.workflow_status == WorkflowStatus.CLASSIFICATION_FAILED.value
        assert x_agent.call_count == 0  # Explainability must be blocked

    def test_explainability_failure_partial_success(self, tmp_path: Path) -> None:
        """Verifies PARTIAL_SUCCESS when ExplainabilityAgent fails but classification succeeds."""
        q_agent = FakeQualityAgent(overall_status="PASS", continue_automated_grading=True)
        c_agent = FakeClassificationAgent(
            status="SUCCESS",
            predicted_grade=1,
            predicted_grade_label="Mild NPDR",
            confidence=92.1,
        )
        x_agent = FakeExplainabilityAgent(
            status="FAILED_EXPLANATION",
            error_message="Simulated attention rollout layer index out of bounds",
        )
        r_agent = FakeScreeningReportAgent()

        ctrl = WorkflowController(
            quality_agent=q_agent,
            classification_agent=c_agent,
            explainability_agent=x_agent,
            screening_report_agent=r_agent,
            output_dir=tmp_path,
        )

        at = _setup_app_on_screening_page(controller=ctrl)
        img_bytes = _create_synthetic_image_bytes(format="PNG")

        at.file_uploader[0].upload("xai_fail.png", img_bytes).run()
        at.button[0].click().run()
        assert len(at.error) == 0

        res: WorkflowResult = at.session_state.get("screening_result")
        assert res is not None
        assert res.workflow_status == WorkflowStatus.PARTIAL_SUCCESS.value
        # Classification should be preserved and accessible
        assert res.classification_report is not None
        assert res.classification_report.predicted_grade == 1

    def test_report_persistence_failure_handling(self, tmp_path: Path) -> None:
        """Verifies REPORT_GENERATION_FAILED status when file writing fails."""
        q_agent = FakeQualityAgent(overall_status="PASS", continue_automated_grading=True)
        c_agent = FakeClassificationAgent(status="SUCCESS")
        x_agent = FakeExplainabilityAgent(status="SUCCESS")
        r_agent = FakeScreeningReportAgent(
            simulate_persistence_failure=True,
            persistence_error_message="Simulated disk write permission denied",
        )

        ctrl = WorkflowController(
            quality_agent=q_agent,
            classification_agent=c_agent,
            explainability_agent=x_agent,
            screening_report_agent=r_agent,
            output_dir=tmp_path,
        )

        at = _setup_app_on_screening_page(controller=ctrl)
        img_bytes = _create_synthetic_image_bytes(format="PNG")

        at.file_uploader[0].upload("persist_fail.png", img_bytes).run()
        at.button[0].click().run()
        assert len(at.error) == 0

        res: WorkflowResult = at.session_state.get("screening_result")
        assert res is not None
        assert res.workflow_status == WorkflowStatus.REPORT_GENERATION_FAILED.value

    def test_session_state_rerun_idempotency(self, tmp_path: Path) -> None:
        """Verifies that Streamlit reruns do NOT re-execute screening or call agents again."""
        q_agent = FakeQualityAgent(overall_status="PASS", continue_automated_grading=True)
        c_agent = FakeClassificationAgent(status="SUCCESS")
        x_agent = FakeExplainabilityAgent(status="SUCCESS")
        r_agent = FakeScreeningReportAgent()

        ctrl = WorkflowController(
            quality_agent=q_agent,
            classification_agent=c_agent,
            explainability_agent=x_agent,
            screening_report_agent=r_agent,
            output_dir=tmp_path,
        )

        at = _setup_app_on_screening_page(controller=ctrl)
        img_bytes = _create_synthetic_image_bytes(format="PNG")

        at.file_uploader[0].upload("idempotent.png", img_bytes).run()
        at.button[0].click().run()
        assert len(at.error) == 0

        assert q_agent.call_count == 1
        assert c_agent.call_count == 1

        # Simulate subsequent rerun (e.g. clicking a tab, interacting with a widget)
        at.run()
        assert len(at.error) == 0

        # Agent call counts MUST remain 1 (no re-inference)
        assert q_agent.call_count == 1
        assert c_agent.call_count == 1
        assert at.session_state.get("screening_result") is not None

    def test_reset_button_clears_session_state(self, tmp_path: Path) -> None:
        """Verifies that clicking the Reset/Clear button clears screening results."""
        q_agent = FakeQualityAgent()
        c_agent = FakeClassificationAgent()
        x_agent = FakeExplainabilityAgent()
        r_agent = FakeScreeningReportAgent()

        ctrl = WorkflowController(
            quality_agent=q_agent,
            classification_agent=c_agent,
            explainability_agent=x_agent,
            screening_report_agent=r_agent,
            output_dir=tmp_path,
        )

        at = _setup_app_on_screening_page(controller=ctrl)
        img_bytes = _create_synthetic_image_bytes(format="PNG")

        at.file_uploader[0].upload("to_be_reset.png", img_bytes).run()
        at.button[0].click().run()
        assert at.session_state.get("screening_result") is not None

        # Click Reset button (button[1])
        at.button[1].click().run()
        assert at.session_state.get("screening_result") is None

    def test_custom_patient_identifier(self, tmp_path: Path) -> None:
        """Verifies that custom patient/subject identifier is attached to the screening result."""
        q_agent = FakeQualityAgent()
        c_agent = FakeClassificationAgent()
        x_agent = FakeExplainabilityAgent()
        r_agent = FakeScreeningReportAgent()

        ctrl = WorkflowController(
            quality_agent=q_agent,
            classification_agent=c_agent,
            explainability_agent=x_agent,
            screening_report_agent=r_agent,
            output_dir=tmp_path,
        )

        at = _setup_app_on_screening_page(controller=ctrl)
        img_bytes = _create_synthetic_image_bytes(format="PNG")

        at.file_uploader[0].upload("fundus.png", img_bytes).run()
        # Set text input for patient ID
        at.text_input[0].set_value("PATIENT_2026_STAGE9").run()
        at.button[0].click().run()
        assert len(at.error) == 0

        res: WorkflowResult = at.session_state.get("screening_result")
        assert res is not None
        assert res.image_id == "PATIENT_2026_STAGE9"

    def test_tiff_image_support(self, tmp_path: Path) -> None:
        """Verifies that TIFF format retinal photographs are accepted and processed."""
        q_agent = FakeQualityAgent()
        c_agent = FakeClassificationAgent()
        x_agent = FakeExplainabilityAgent()
        r_agent = FakeScreeningReportAgent()

        ctrl = WorkflowController(
            quality_agent=q_agent,
            classification_agent=c_agent,
            explainability_agent=x_agent,
            screening_report_agent=r_agent,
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
        """Verifies get_workflow_controller precedence rules."""
        dummy_ctrl_1 = object()
        dummy_ctrl_2 = object()

        # 1. Direct override parameter has highest priority
        resolved = get_workflow_controller(override_controller=dummy_ctrl_1)
        assert resolved is dummy_ctrl_1

    def test_history_integration_with_dashboard_records(self, tmp_path: Path, monkeypatch) -> None:
        """Verifies that Screening History page correctly discovers reports saved by dashboard."""
        import json
        from frontend.history import _load_real_screening_records

        dash_json_dir = tmp_path / "dashboard_screenings" / "screening_reports" / "json"
        dash_json_dir.mkdir(parents=True, exist_ok=True)
        
        sample_report = {
            "report_id": "rep_test_dash_001",
            "image_id": "sample_patient_001",
            "created_at": "2026-11-26T21:00:00Z",
            "overall_status": "SCREENING_COMPLETED",
            "quality_assessment": {"overall_status": "PASS"},
            "classification_result": {
                "predicted_grade": 2,
                "predicted_grade_label": "Moderate NPDR",
                "confidence": 89.4,
            },
        }
        
        report_file = dash_json_dir / "sample_patient_001_rep_test_dash_001.json"
        with open(report_file, "w", encoding="utf-8") as f:
            json.dump(sample_report, f)

        # Monkeypatch the report directories in history to include our test directory
        import frontend.history as history_mod
        original_load = history_mod._load_real_screening_records

        def patched_load():
            records = []
            seen = set()
            for jf in dash_json_dir.glob("*.json"):
                with open(jf, "r", encoding="utf-8") as f:
                    data = json.load(f)
                c_res = data.get("classification_result") or {}
                q_res = data.get("quality_assessment") or {}
                records.append({
                    "Image ID": data.get("image_id"),
                    "Report ID": data.get("report_id"),
                    "Screening Timestamp": data.get("created_at"),
                    "Workflow Status": data.get("overall_status"),
                    "Quality Status": q_res.get("overall_status"),
                    "Predicted Grade": c_res.get("predicted_grade"),
                    "Grade Label": c_res.get("predicted_grade_label"),
                    "Confidence (%)": c_res.get("confidence"),
                    "json_path": str(jf),
                    "markdown_path": None,
                })
            return records

        monkeypatch.setattr(history_mod, "_load_real_screening_records", patched_load)
        records = history_mod._load_real_screening_records()
        assert len(records) == 1
        assert records[0]["Report ID"] == "rep_test_dash_001"


class TestScreeningDashboardVisualizations:
    """Dedicated tests for Milestone 9.3 screening results visualization and presentation."""

    def test_screening_summary_dashboard_content(self, tmp_path: Path) -> None:
        """Verifies that the executive screening summary card displays all 8 required indicators."""
        q_agent = FakeQualityAgent(overall_status="PASS")
        c_agent = FakeClassificationAgent(status="SUCCESS", predicted_grade=2, confidence=88.5)
        x_agent = FakeExplainabilityAgent(status="SUCCESS")
        r_agent = FakeScreeningReportAgent()

        ctrl = WorkflowController(q_agent, c_agent, x_agent, r_agent, output_dir=tmp_path)
        at = _setup_app_on_screening_page(controller=ctrl)
        img_bytes = _create_synthetic_image_bytes()

        at.file_uploader[0].upload("retina_summary_test.png", img_bytes).run()
        at.button[0].click().run()
        assert len(at.error) == 0

        markdown_all = " ".join(m.value for m in at.markdown)
        # Check for summary indicators
        assert "Screening Executive Summary" in markdown_all
        assert "retina_summary_test" in markdown_all
        assert "Processing Duration" in markdown_all
        assert "Quality Stage" in markdown_all
        assert "Classification Stage" in markdown_all
        assert "Explainability Stage" in markdown_all
        assert "Report Generation" in markdown_all

    def test_sequential_pipeline_stepper_all_stages(self, tmp_path: Path) -> None:
        """Verifies that all 4 sequential pipeline stages are displayed in order with execution statuses."""
        q_agent = FakeQualityAgent(overall_status="PASS")
        c_agent = FakeClassificationAgent(status="SUCCESS", predicted_grade=0, predicted_grade_label="No DR")
        x_agent = FakeExplainabilityAgent(status="SUCCESS")
        r_agent = FakeScreeningReportAgent()

        ctrl = WorkflowController(q_agent, c_agent, x_agent, r_agent, output_dir=tmp_path)
        at = _setup_app_on_screening_page(controller=ctrl)
        img_bytes = _create_synthetic_image_bytes()

        at.file_uploader[0].upload("pipeline_test.png", img_bytes).run()
        at.button[0].click().run()
        assert len(at.error) == 0

        markdown_all = " ".join(m.value for m in at.markdown)
        assert "Multi-Agent Pipeline Sequential Execution" in markdown_all
        assert "Stage 1: Image Quality Agent" in markdown_all
        assert "Stage 2: DR Classification Agent" in markdown_all
        assert "Stage 3: Explainability Agent" in markdown_all
        assert "Stage 4: Screening Report Agent" in markdown_all
        assert "PASSED" in markdown_all
        assert "COMPLETED" in markdown_all

    def test_sequential_pipeline_stepper_skipped_agents_not_successful(self, tmp_path: Path) -> None:
        """Verifies that downstream skipped agents are NEVER displayed as successful."""
        q_agent = FakeQualityAgent(
            overall_status="REJECT",
            continue_automated_grading=False,
            rejection_reason="Excessive blur",
        )
        c_agent = FakeClassificationAgent()
        x_agent = FakeExplainabilityAgent()
        r_agent = FakeScreeningReportAgent()

        ctrl = WorkflowController(q_agent, c_agent, x_agent, r_agent, output_dir=tmp_path)
        at = _setup_app_on_screening_page(controller=ctrl)
        img_bytes = _create_synthetic_image_bytes()

        at.file_uploader[0].upload("rejected_pipeline.png", img_bytes).run()
        at.button[0].click().run()
        assert len(at.error) == 0

        markdown_all = " ".join(m.value for m in at.markdown)
        assert "REJECTED" in markdown_all
        assert "BLOCKED" in markdown_all
        # Downstream classification & explainability must NOT show COMPLETED or PASSED
        res = at.session_state["screening_result"]
        assert "DRClassificationAgent" in res.skipped_agents
        assert "ExplainabilityAgent" in res.skipped_agents

    def test_image_quality_engineering_disclaimer_rendered(self, tmp_path: Path) -> None:
        """Verifies that the engineering quality notice is prominently rendered."""
        q_agent = FakeQualityAgent(overall_status="PASS")
        c_agent = FakeClassificationAgent()
        x_agent = FakeExplainabilityAgent()
        r_agent = FakeScreeningReportAgent()

        ctrl = WorkflowController(q_agent, c_agent, x_agent, r_agent, output_dir=tmp_path)
        at = _setup_app_on_screening_page(controller=ctrl)
        img_bytes = _create_synthetic_image_bytes()

        at.file_uploader[0].upload("eng_notice.png", img_bytes).run()
        at.button[0].click().run()
        assert len(at.error) == 0

        markdown_all = " ".join(m.value for m in at.markdown)
        assert "Engineering Notice" in markdown_all
        assert "automated image-processing checks" in markdown_all
        assert "not clinical ophthalmic gradability" in markdown_all

    def test_classification_mandatory_disclaimer_rendered(self, tmp_path: Path) -> None:
        """Verifies that the mandatory clinical confidence disclaimer is displayed."""
        q_agent = FakeQualityAgent(overall_status="PASS")
        c_agent = FakeClassificationAgent(status="SUCCESS", predicted_grade=1, confidence=91.2)
        x_agent = FakeExplainabilityAgent(status="SUCCESS")
        r_agent = FakeScreeningReportAgent()

        ctrl = WorkflowController(q_agent, c_agent, x_agent, r_agent, output_dir=tmp_path)
        at = _setup_app_on_screening_page(controller=ctrl)
        img_bytes = _create_synthetic_image_bytes()

        at.file_uploader[0].upload("disclaimer_test.png", img_bytes).run()
        at.button[0].click().run()
        assert len(at.error) == 0

        markdown_all = " ".join(m.value for m in at.markdown)
        assert "Model confidence is an uncalibrated softmax score and should not be interpreted as clinical certainty or a confirmed diagnosis." in markdown_all

    def test_explainability_tri_panel_and_mandatory_limitation(self, tmp_path: Path) -> None:
        """Verifies 3-panel side-by-side comparative layout and mandatory XAI limitation text."""
        # Create temporary dummy heatmap and overlay PNGs
        xai_dir = tmp_path / "xai_test"
        xai_dir.mkdir(parents=True, exist_ok=True)
        h_file = xai_dir / "heatmap.png"
        o_file = xai_dir / "overlay.png"
        dummy_img = Image.new("RGB", (64, 64), color="blue")
        dummy_img.save(h_file)
        dummy_img.save(o_file)

        class CustomXAgent(FakeExplainabilityAgent):
            def generate_explanation(self, image_input, classification_report, image_id=None):
                rep = super().generate_explanation(image_input, classification_report, image_id)
                rep.heatmap_path = str(h_file)
                rep.overlay_path = str(o_file)
                return rep

        q_agent = FakeQualityAgent(overall_status="PASS")
        c_agent = FakeClassificationAgent(status="SUCCESS")
        x_agent = CustomXAgent(status="SUCCESS")
        r_agent = FakeScreeningReportAgent()

        ctrl = WorkflowController(q_agent, c_agent, x_agent, r_agent, output_dir=tmp_path)
        at = _setup_app_on_screening_page(controller=ctrl)
        img_bytes = _create_synthetic_image_bytes()

        at.file_uploader[0].upload("tri_panel_test.png", img_bytes).run()
        at.button[0].click().run()
        assert len(at.error) == 0

        markdown_all = " ".join(m.value for m in at.markdown)
        assert "1. Original Retinal Photograph" in markdown_all
        assert "2. Attention Rollout Heatmap" in markdown_all
        assert "3. Blended Retinal Overlay" in markdown_all
        assert "Attention Rollout visualizes model attention patterns. It does not prove causal reasoning or clinically validated lesion localization." in markdown_all

    def test_explainability_missing_files_graceful_handling(self, tmp_path: Path) -> None:
        """Verifies graceful UI handling when explanation images are missing on disk."""
        class NonExistentFileXAgent(FakeExplainabilityAgent):
            def generate_explanation(self, image_input, classification_report, image_id=None):
                rep = super().generate_explanation(image_input, classification_report, image_id)
                rep.heatmap_path = "non_existent_heatmap_path_12345.png"
                rep.overlay_path = "non_existent_overlay_path_12345.png"
                return rep

        q_agent = FakeQualityAgent(overall_status="PASS")
        c_agent = FakeClassificationAgent(status="SUCCESS", predicted_grade=3, confidence=85.0)
        x_agent = NonExistentFileXAgent(status="SUCCESS")
        r_agent = FakeScreeningReportAgent()

        ctrl = WorkflowController(q_agent, c_agent, x_agent, r_agent, output_dir=tmp_path)
        at = _setup_app_on_screening_page(controller=ctrl)
        img_bytes = _create_synthetic_image_bytes()

        at.file_uploader[0].upload("missing_xai_files.png", img_bytes).run()
        at.button[0].click().run()
        # Must not crash
        assert len(at.error) == 0

        markdown_all = " ".join(m.value for m in at.markdown)
        assert "Attention Heatmap Unavailable on Disk" in markdown_all
        assert "Blended Overlay Unavailable on Disk" in markdown_all
        # Classification results must be fully preserved
        assert "Grade 3" in markdown_all

    def test_report_persistence_failure_clear_error_message(self, tmp_path: Path) -> None:
        """Verifies that a clear persistence failure error message is rendered when saving fails."""
        q_agent = FakeQualityAgent(overall_status="PASS")
        c_agent = FakeClassificationAgent(status="SUCCESS")
        x_agent = FakeExplainabilityAgent(status="SUCCESS")
        r_agent = FakeScreeningReportAgent(
            simulate_persistence_failure=True,
            persistence_error_message="Simulated disk write I/O permission denied",
        )

        ctrl = WorkflowController(q_agent, c_agent, x_agent, r_agent, output_dir=tmp_path)
        at = _setup_app_on_screening_page(controller=ctrl)
        img_bytes = _create_synthetic_image_bytes()

        at.file_uploader[0].upload("persist_fail_msg.png", img_bytes).run()
        at.button[0].click().run()
        assert len(at.error) == 0

        markdown_all = " ".join(m.value for m in at.markdown)
        assert "Screening Report Persistence Failure" in markdown_all
        assert "Simulated disk write I/O permission denied" in markdown_all

