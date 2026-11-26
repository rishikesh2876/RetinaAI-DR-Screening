"""Unit tests for RetinaAI Central Workflow Controller.

Verifies end-to-end multi-agent orchestration using pure synthetic images
and injected test doubles (fakes/stubs) for the specialist agents.

Zero ViT checkpoints, zero GPU tensor operations, and zero real retinal
photographs are utilized in this test suite.

Covers all 22 required workflow controller test scenarios:
1. Quality PASS -> Classification SUCCESS -> Explanation SUCCESS -> Report generated.
2. Quality BORDERLINE -> All subsequent agents execute -> Warnings preserved.
3. Quality REJECT -> Classification and XAI skipped -> Rejection report generated.
4. Quality INVALID_INPUT -> Classification and XAI skipped.
5. Classification failure -> XAI skipped -> Report generated.
6. Classification success + explanation failure -> Classification preserved in report.
7. Explanation blocked by classification failure -> Expected skip, not system error.
8. Report-generation failure -> Controller reports failure without claiming success.
9. Quality agent raises an exception.
10. Classification agent raises an exception.
11. Explainability agent raises an exception.
12. Report agent raises an exception.
13. Image ID is propagated consistently to all agents.
14. Execution sequence is recorded correctly.
15. Skipped agents are recorded correctly.
16. Quality warnings are preserved.
17. Classification probabilities and confidence remain unchanged.
18. Explanation artifact paths remain unchanged.
19. No specialist agent is accidentally executed twice.
20. Two separate runs produce distinct workflow IDs.
21. Report persistence failure detected -> REPORT_GENERATION_FAILED with upstream preserved.
22. save_reports=False does not falsely trigger persistence failure.
"""

from pathlib import Path
from typing import Optional, List, Dict, Any, Union
import numpy as np
from PIL import Image
import pytest

from src.orchestration.workflow_controller import WorkflowController
from src.schemas.agent_schemas import (
    QualityReport,
    ClassificationReport,
    ExplanationReport,
    ScreeningReport,
    OverallQualityStatus,
    ClassificationStatus,
    ExplanationStatus,
    ScreeningStatus,
    WorkflowStatus,
    WorkflowResult,
)


# =========================================================================
# Test Doubles (Fake Specialist Agents)
# =========================================================================
class FakeQualityAgent:
    def __init__(
        self,
        overall_status: str = "PASS",
        continue_automated_grading: bool = True,
        quality_warnings: Optional[List[str]] = None,
        rejection_reason: Optional[str] = None,
        should_raise: bool = False,
    ) -> None:
        self.overall_status = overall_status
        self.continue_automated_grading = continue_automated_grading
        self.quality_warnings = quality_warnings or []
        self.rejection_reason = rejection_reason
        self.should_raise = should_raise
        self.call_count = 0
        self.received_image_id: Optional[str] = None

    def assess_image(self, image_input: Any, image_id: Optional[str] = None) -> QualityReport:
        self.call_count += 1
        self.received_image_id = image_id
        if self.should_raise:
            raise RuntimeError("FakeQualityAgent simulated hardware error")
        return QualityReport(
            image_id=image_id or "synth_img",
            blur_variance=120.0 if self.overall_status == "PASS" else 45.0,
            blur_status="SHARP" if self.overall_status == "PASS" else "EXCESSIVE_BLUR",
            mean_retinal_intensity=85.0 if self.overall_status == "PASS" else 15.0,
            exposure_status="NORMAL_EXPOSURE" if self.overall_status == "PASS" else "SEVERELY_UNDEREXPOSED",
            overall_status=self.overall_status,
            continue_automated_grading=self.continue_automated_grading,
            quality_warnings=list(self.quality_warnings),
            rejection_reason=self.rejection_reason,
        )


class FakeClassificationAgent:
    def __init__(
        self,
        status: str = "SUCCESS",
        predicted_grade: int = 2,
        predicted_grade_label: str = "Moderate NPDR",
        confidence: float = 88.5,
        class_probabilities: Optional[Dict[str, float]] = None,
        quality_warnings: Optional[List[str]] = None,
        error_message: Optional[str] = None,
        should_raise: bool = False,
    ) -> None:
        self.status = status
        self.predicted_grade = predicted_grade
        self.predicted_grade_label = predicted_grade_label
        self.confidence = confidence
        self.class_probabilities = class_probabilities or {
            "0": 0.02,
            "1": 0.05,
            "2": 0.885,
            "3": 0.03,
            "4": 0.015,
        }
        self.quality_warnings = quality_warnings or []
        self.error_message = error_message
        self.should_raise = should_raise
        self.call_count = 0
        self.received_image_id: Optional[str] = None
        self.received_quality_report: Optional[QualityReport] = None

    def classify_image(
        self,
        image_input: Any,
        quality_report: Optional[QualityReport] = None,
        image_id: Optional[str] = None,
    ) -> ClassificationReport:
        self.call_count += 1
        self.received_image_id = image_id
        self.received_quality_report = quality_report
        if self.should_raise:
            raise RuntimeError("FakeClassificationAgent simulated inference timeout")
        return ClassificationReport(
            image_id=image_id or "synth_img",
            status=self.status,
            predicted_grade=self.predicted_grade if self.status == "SUCCESS" else None,
            predicted_grade_label=self.predicted_grade_label if self.status == "SUCCESS" else None,
            confidence=self.confidence if self.status == "SUCCESS" else None,
            class_probabilities=self.class_probabilities if self.status == "SUCCESS" else {},
            model_name="vit_tiny_patch16_224.augreg_in21k_ft_in1k",
            model_checkpoint="checkpoints/vit/original/best_model.pth",
            device="cpu",
            quality_status=quality_report.overall_status if quality_report else None,
            quality_warnings=list(self.quality_warnings),
            error_message=self.error_message,
        )


class FakeExplainabilityAgent:
    def __init__(
        self,
        status: str = "SUCCESS",
        error_message: Optional[str] = None,
        should_raise: bool = False,
    ) -> None:
        self.status = status
        self.error_message = error_message
        self.should_raise = should_raise
        self.call_count = 0
        self.received_image_id: Optional[str] = None
        self.received_classification_report: Optional[ClassificationReport] = None

    def generate_explanation(
        self,
        image_input: Any,
        classification_report: ClassificationReport,
        image_id: Optional[str] = None,
    ) -> ExplanationReport:
        self.call_count += 1
        self.received_image_id = image_id
        self.received_classification_report = classification_report
        if self.should_raise:
            raise RuntimeError("FakeExplainabilityAgent simulated rollout CUDA OOM")
        res_id = image_id or classification_report.image_id
        return ExplanationReport(
            image_id=res_id,
            status=self.status,
            predicted_grade=classification_report.predicted_grade,
            predicted_grade_label=classification_report.predicted_grade_label,
            confidence=classification_report.confidence,
            attention_map_path=f"outputs/agentic/explanations/individual/{res_id}/attention_map.png" if self.status == "SUCCESS" else None,
            heatmap_path=f"outputs/agentic/explanations/individual/{res_id}/heatmap.png" if self.status == "SUCCESS" else None,
            overlay_path=f"outputs/agentic/explanations/individual/{res_id}/overlay.png" if self.status == "SUCCESS" else None,
            model_name="vit_tiny_patch16_224.augreg_in21k_ft_in1k",
            model_checkpoint="checkpoints/vit/original/best_model.pth",
            method="Attention Rollout",
            execution_device="cpu",
            error_message=self.error_message,
        )


class FakeScreeningReportAgent:
    def __init__(
        self,
        should_raise: bool = False,
        simulate_persistence_failure: bool = False,
        persistence_error_message: Optional[str] = None,
    ) -> None:
        self.should_raise = should_raise
        self.simulate_persistence_failure = simulate_persistence_failure
        self.persistence_error_message = persistence_error_message
        self.call_count = 0
        self.received_image_id: Optional[str] = None
        self.received_quality_report: Optional[QualityReport] = None
        self.received_classification_report: Optional[ClassificationReport] = None
        self.received_explanation_report: Optional[ExplanationReport] = None

    def generate_report(
        self,
        quality_report: Optional[QualityReport],
        classification_report: Optional[ClassificationReport],
        explanation_report: Optional[ExplanationReport] = None,
        image_id: Optional[str] = None,
        save_outputs: bool = True,
    ) -> ScreeningReport:
        self.call_count += 1
        self.received_image_id = image_id
        self.received_quality_report = quality_report
        self.received_classification_report = classification_report
        self.received_explanation_report = explanation_report
        if self.should_raise:
            raise RuntimeError("FakeScreeningReportAgent simulated disk failure")

        res_id = image_id or (quality_report.image_id if quality_report else "unknown")
        
        # Determine overall screening status matching logic
        if quality_report is None:
            ov_status = ScreeningStatus.SCREENING_FAILED.value
        elif not quality_report.continue_automated_grading:
            ov_status = ScreeningStatus.IMAGE_REJECTED.value
        elif classification_report is None or classification_report.status != "SUCCESS":
            ov_status = ScreeningStatus.CLASSIFICATION_FAILED.value
        elif explanation_report is None or explanation_report.status != "SUCCESS":
            ov_status = ScreeningStatus.CLASSIFICATION_COMPLETED_EXPLANATION_UNAVAILABLE.value
        elif quality_report.overall_status == "BORDERLINE" or len(quality_report.quality_warnings) > 0:
            ov_status = ScreeningStatus.SCREENING_COMPLETED_WITH_WARNINGS.value
        else:
            ov_status = ScreeningStatus.SCREENING_COMPLETED.value

        if self.simulate_persistence_failure:
            json_path = None
            markdown_path = None
            err_msg = self.persistence_error_message or "File persistence error: simulated disk write failure"
        elif save_outputs:
            json_path = f"outputs/screening_reports/json/{res_id}.json"
            markdown_path = f"outputs/screening_reports/markdown/{res_id}.md"
            err_msg = None
        else:
            json_path = None
            markdown_path = None
            err_msg = None

        return ScreeningReport(
            report_id=f"rep_fake_{res_id}",
            image_id=res_id,
            created_at="2026-11-26T20:00:00Z",
            overall_status=ov_status,
            quality_assessment=quality_report,
            classification_result=classification_report,
            explainability_result=explanation_report,
            warnings=quality_report.quality_warnings if quality_report else [],
            json_path=json_path,
            markdown_path=markdown_path,
            error_message=err_msg,
        )


# =========================================================================
# Fixtures
# =========================================================================
@pytest.fixture
def synthetic_image() -> Image.Image:
    """Creates a 64x64 synthetic RGB test image in-memory."""
    arr = np.linspace(0, 255, 64 * 64 * 3, dtype=np.uint8).reshape((64, 64, 3))
    return Image.fromarray(arr, mode="RGB")


@pytest.fixture
def temp_output_dir(tmp_path: Path) -> Path:
    return tmp_path / "workflow_test_output"


# =========================================================================
# Scenario 1: Quality PASS -> Classification SUCCESS -> Explanation SUCCESS
# =========================================================================
def test_1_full_workflow_success(synthetic_image: Image.Image, temp_output_dir: Path):
    q_agent = FakeQualityAgent(overall_status="PASS")
    c_agent = FakeClassificationAgent(status="SUCCESS")
    x_agent = FakeExplainabilityAgent(status="SUCCESS")
    r_agent = FakeScreeningReportAgent()

    controller = WorkflowController(
        quality_agent=q_agent,
        classification_agent=c_agent,
        explainability_agent=x_agent,
        screening_report_agent=r_agent,
        output_dir=temp_output_dir,
    )

    result = controller.run_screening(synthetic_image, image_id="synth_001")

    assert result.workflow_status == WorkflowStatus.SUCCESS.value
    assert result.screening_report.overall_status == ScreeningStatus.SCREENING_COMPLETED.value
    assert q_agent.call_count == 1
    assert c_agent.call_count == 1
    assert x_agent.call_count == 1
    assert r_agent.call_count == 1
    assert len(result.skipped_agents) == 0
    assert result.executed_agents == [
        "ImageQualityAgent",
        "DRClassificationAgent",
        "ExplainabilityAgent",
        "ScreeningReportAgent",
    ]


# =========================================================================
# Scenario 2: Quality BORDERLINE -> Warnings preserved -> SUCCESS_WITH_WARNINGS
# =========================================================================
def test_2_quality_borderline_warnings_preserved(synthetic_image: Image.Image, temp_output_dir: Path):
    q_agent = FakeQualityAgent(
        overall_status="BORDERLINE",
        continue_automated_grading=True,
        quality_warnings=["Edge artifact present."],
    )
    c_agent = FakeClassificationAgent(status="SUCCESS")
    x_agent = FakeExplainabilityAgent(status="SUCCESS")
    r_agent = FakeScreeningReportAgent()

    controller = WorkflowController(
        quality_agent=q_agent,
        classification_agent=c_agent,
        explainability_agent=x_agent,
        screening_report_agent=r_agent,
        output_dir=temp_output_dir,
    )

    result = controller.run_screening(synthetic_image, image_id="synth_borderline")

    assert result.workflow_status == WorkflowStatus.SUCCESS_WITH_WARNINGS.value
    assert result.screening_report.overall_status == ScreeningStatus.SCREENING_COMPLETED_WITH_WARNINGS.value
    assert "Edge artifact present." in result.warnings
    assert c_agent.call_count == 1
    assert x_agent.call_count == 1
    assert r_agent.call_count == 1


# =========================================================================
# Scenario 3: Quality REJECT -> Classification & XAI skipped -> IMAGE_REJECTED
# =========================================================================
def test_3_quality_reject_skips_downstream(synthetic_image: Image.Image, temp_output_dir: Path):
    q_agent = FakeQualityAgent(
        overall_status="REJECT",
        continue_automated_grading=False,
        rejection_reason="Excessive blur detected.",
    )
    c_agent = FakeClassificationAgent()
    x_agent = FakeExplainabilityAgent()
    r_agent = FakeScreeningReportAgent()

    controller = WorkflowController(
        quality_agent=q_agent,
        classification_agent=c_agent,
        explainability_agent=x_agent,
        screening_report_agent=r_agent,
        output_dir=temp_output_dir,
    )

    result = controller.run_screening(synthetic_image, image_id="synth_rejected")

    assert result.workflow_status == WorkflowStatus.IMAGE_REJECTED.value
    assert result.screening_report.overall_status == ScreeningStatus.IMAGE_REJECTED.value
    assert q_agent.call_count == 1
    assert c_agent.call_count == 0  # SKIPPED
    assert x_agent.call_count == 0  # SKIPPED
    assert r_agent.call_count == 1  # EXECUTED
    assert "DRClassificationAgent" in result.skipped_agents
    assert "ExplainabilityAgent" in result.skipped_agents
    assert result.skipped_agents["DRClassificationAgent"] == "QUALITY_REJECT"


# =========================================================================
# Scenario 4: Quality INVALID_INPUT -> Classification & XAI skipped
# =========================================================================
def test_4_quality_invalid_input_skips_downstream(synthetic_image: Image.Image, temp_output_dir: Path):
    q_agent = FakeQualityAgent(
        overall_status="INVALID_INPUT",
        continue_automated_grading=False,
        rejection_reason="Non-fundus or corrupt image file.",
    )
    c_agent = FakeClassificationAgent()
    x_agent = FakeExplainabilityAgent()
    r_agent = FakeScreeningReportAgent()

    controller = WorkflowController(
        quality_agent=q_agent,
        classification_agent=c_agent,
        explainability_agent=x_agent,
        screening_report_agent=r_agent,
        output_dir=temp_output_dir,
    )

    result = controller.run_screening(synthetic_image, image_id="synth_invalid")

    assert result.workflow_status == WorkflowStatus.IMAGE_REJECTED.value
    assert c_agent.call_count == 0
    assert x_agent.call_count == 0
    assert r_agent.call_count == 1
    assert result.skipped_agents["DRClassificationAgent"] == "QUALITY_INVALID_INPUT"


# =========================================================================
# Scenario 5: Classification failure -> XAI skipped -> CLASSIFICATION_FAILED
# =========================================================================
def test_5_classification_failure_skips_xai(synthetic_image: Image.Image, temp_output_dir: Path):
    q_agent = FakeQualityAgent(overall_status="PASS")
    c_agent = FakeClassificationAgent(
        status="FAILED_CLASSIFICATION",
        error_message="Feature dimension mismatch.",
    )
    x_agent = FakeExplainabilityAgent()
    r_agent = FakeScreeningReportAgent()

    controller = WorkflowController(
        quality_agent=q_agent,
        classification_agent=c_agent,
        explainability_agent=x_agent,
        screening_report_agent=r_agent,
        output_dir=temp_output_dir,
    )

    result = controller.run_screening(synthetic_image, image_id="synth_clf_fail")

    assert result.workflow_status == WorkflowStatus.CLASSIFICATION_FAILED.value
    assert result.screening_report.overall_status == ScreeningStatus.CLASSIFICATION_FAILED.value
    assert q_agent.call_count == 1
    assert c_agent.call_count == 1
    assert x_agent.call_count == 0  # SKIPPED
    assert r_agent.call_count == 1  # EXECUTED
    assert "ExplainabilityAgent" in result.skipped_agents


# =========================================================================
# Scenario 6: Classification success + explanation failure -> PARTIAL_SUCCESS
# =========================================================================
def test_6_explanation_failure_preserves_classification(synthetic_image: Image.Image, temp_output_dir: Path):
    q_agent = FakeQualityAgent(overall_status="PASS")
    c_agent = FakeClassificationAgent(status="SUCCESS", predicted_grade=3, confidence=91.2)
    x_agent = FakeExplainabilityAgent(status="FAILED_EXPLANATION", error_message="Attention matrix singular.")
    r_agent = FakeScreeningReportAgent()

    controller = WorkflowController(
        quality_agent=q_agent,
        classification_agent=c_agent,
        explainability_agent=x_agent,
        screening_report_agent=r_agent,
        output_dir=temp_output_dir,
    )

    result = controller.run_screening(synthetic_image, image_id="synth_xai_fail")

    assert result.workflow_status == WorkflowStatus.PARTIAL_SUCCESS.value
    assert result.classification_report.predicted_grade == 3
    assert result.classification_report.confidence == 91.2
    assert q_agent.call_count == 1
    assert c_agent.call_count == 1
    assert x_agent.call_count == 1
    assert r_agent.call_count == 1


# =========================================================================
# Scenario 7: Explanation blocked by classification failure -> Expected skip
# =========================================================================
def test_7_explanation_blocked_is_recorded_as_skip(synthetic_image: Image.Image, temp_output_dir: Path):
    q_agent = FakeQualityAgent(overall_status="PASS")
    c_agent = FakeClassificationAgent(status="FAILED_CLASSIFICATION")
    x_agent = FakeExplainabilityAgent()
    r_agent = FakeScreeningReportAgent()

    controller = WorkflowController(
        quality_agent=q_agent,
        classification_agent=c_agent,
        explainability_agent=x_agent,
        screening_report_agent=r_agent,
        output_dir=temp_output_dir,
    )

    result = controller.run_screening(synthetic_image, image_id="synth_skip_xai")

    assert result.skipped_agents["ExplainabilityAgent"] == "CLASSIFICATION_FAILED_CLASSIFICATION"
    assert x_agent.call_count == 0
    assert result.error_message is not None


# =========================================================================
# Scenario 8: Report-generation failure -> REPORT_GENERATION_FAILED
# =========================================================================
def test_8_report_generation_failure(synthetic_image: Image.Image, temp_output_dir: Path):
    q_agent = FakeQualityAgent(overall_status="PASS")
    c_agent = FakeClassificationAgent(status="SUCCESS")
    x_agent = FakeExplainabilityAgent(status="SUCCESS")
    r_agent = FakeScreeningReportAgent(should_raise=True)

    controller = WorkflowController(
        quality_agent=q_agent,
        classification_agent=c_agent,
        explainability_agent=x_agent,
        screening_report_agent=r_agent,
        output_dir=temp_output_dir,
    )

    result = controller.run_screening(synthetic_image, image_id="synth_rep_fail")

    assert result.workflow_status == WorkflowStatus.REPORT_GENERATION_FAILED.value
    assert result.screening_report is None
    assert "ScreeningReportAgent (FAILED)" in result.executed_agents


# =========================================================================
# Scenario 9: Quality agent raises an exception
# =========================================================================
def test_9_quality_agent_exception(synthetic_image: Image.Image, temp_output_dir: Path):
    q_agent = FakeQualityAgent(should_raise=True)
    c_agent = FakeClassificationAgent()
    x_agent = FakeExplainabilityAgent()
    r_agent = FakeScreeningReportAgent()

    controller = WorkflowController(
        quality_agent=q_agent,
        classification_agent=c_agent,
        explainability_agent=x_agent,
        screening_report_agent=r_agent,
        output_dir=temp_output_dir,
    )

    result = controller.run_screening(synthetic_image, image_id="synth_q_crash")

    assert result.workflow_status == WorkflowStatus.WORKFLOW_FAILED.value
    assert "FakeQualityAgent simulated hardware error" in result.error_message
    assert c_agent.call_count == 0
    assert x_agent.call_count == 0


# =========================================================================
# Scenario 10: Classification agent raises an exception
# =========================================================================
def test_10_classification_agent_exception(synthetic_image: Image.Image, temp_output_dir: Path):
    q_agent = FakeQualityAgent(overall_status="PASS")
    c_agent = FakeClassificationAgent(should_raise=True)
    x_agent = FakeExplainabilityAgent()
    r_agent = FakeScreeningReportAgent()

    controller = WorkflowController(
        quality_agent=q_agent,
        classification_agent=c_agent,
        explainability_agent=x_agent,
        screening_report_agent=r_agent,
        output_dir=temp_output_dir,
    )

    result = controller.run_screening(synthetic_image, image_id="synth_c_crash")

    assert result.workflow_status == WorkflowStatus.WORKFLOW_FAILED.value
    assert "FakeClassificationAgent simulated inference timeout" in result.error_message
    assert x_agent.call_count == 0


# =========================================================================
# Scenario 11: Explainability agent raises an exception
# =========================================================================
def test_11_explainability_agent_exception(synthetic_image: Image.Image, temp_output_dir: Path):
    q_agent = FakeQualityAgent(overall_status="PASS")
    c_agent = FakeClassificationAgent(status="SUCCESS", predicted_grade=1)
    x_agent = FakeExplainabilityAgent(should_raise=True)
    r_agent = FakeScreeningReportAgent()

    controller = WorkflowController(
        quality_agent=q_agent,
        classification_agent=c_agent,
        explainability_agent=x_agent,
        screening_report_agent=r_agent,
        output_dir=temp_output_dir,
    )

    result = controller.run_screening(synthetic_image, image_id="synth_x_crash")

    assert result.workflow_status == WorkflowStatus.PARTIAL_SUCCESS.value
    assert result.classification_report.predicted_grade == 1
    assert any("ExplainabilityAgent raised exception" in w for w in result.warnings)


# =========================================================================
# Scenario 12: Report agent raises an exception (captured safely)
# =========================================================================
def test_12_report_agent_exception_captured_safely(synthetic_image: Image.Image, temp_output_dir: Path):
    q_agent = FakeQualityAgent(overall_status="PASS")
    c_agent = FakeClassificationAgent(status="SUCCESS")
    x_agent = FakeExplainabilityAgent(status="SUCCESS")
    r_agent = FakeScreeningReportAgent(should_raise=True)

    controller = WorkflowController(
        quality_agent=q_agent,
        classification_agent=c_agent,
        explainability_agent=x_agent,
        screening_report_agent=r_agent,
        output_dir=temp_output_dir,
    )

    result = controller.run_screening(synthetic_image, image_id="synth_r_crash")

    assert result.workflow_status == WorkflowStatus.REPORT_GENERATION_FAILED.value
    assert result.screening_report is None


# =========================================================================
# Scenario 13: Image ID is propagated consistently to all agents
# =========================================================================
def test_13_image_id_propagation(synthetic_image: Image.Image, temp_output_dir: Path):
    q_agent = FakeQualityAgent()
    c_agent = FakeClassificationAgent()
    x_agent = FakeExplainabilityAgent()
    r_agent = FakeScreeningReportAgent()

    controller = WorkflowController(
        quality_agent=q_agent,
        classification_agent=c_agent,
        explainability_agent=x_agent,
        screening_report_agent=r_agent,
        output_dir=temp_output_dir,
    )

    expected_id = "patient_SYNTHETIC_XYZ_123"
    result = controller.run_screening(synthetic_image, image_id=expected_id)

    assert result.image_id == expected_id
    assert q_agent.received_image_id == expected_id
    assert c_agent.received_image_id == expected_id
    assert x_agent.received_image_id == expected_id
    assert r_agent.received_image_id == expected_id


# =========================================================================
# Scenario 14: Execution sequence is recorded correctly
# =========================================================================
def test_14_execution_sequence_recorded(synthetic_image: Image.Image, temp_output_dir: Path):
    q_agent = FakeQualityAgent()
    c_agent = FakeClassificationAgent()
    x_agent = FakeExplainabilityAgent()
    r_agent = FakeScreeningReportAgent()

    controller = WorkflowController(
        quality_agent=q_agent,
        classification_agent=c_agent,
        explainability_agent=x_agent,
        screening_report_agent=r_agent,
        output_dir=temp_output_dir,
    )

    result = controller.run_screening(synthetic_image, image_id="synth_seq")

    trace_text = result.get_trace_text()
    assert "1. Image Quality Agent: EXECUTED" in trace_text
    assert "2. DR Classification Agent: EXECUTED" in trace_text
    assert "3. Explainability Agent: EXECUTED" in trace_text
    assert "4. Screening Report Agent: EXECUTED" in trace_text


# =========================================================================
# Scenario 15: Skipped agents are recorded correctly
# =========================================================================
def test_15_skipped_agents_recorded(synthetic_image: Image.Image, temp_output_dir: Path):
    q_agent = FakeQualityAgent(overall_status="REJECT", continue_automated_grading=False)
    c_agent = FakeClassificationAgent()
    x_agent = FakeExplainabilityAgent()
    r_agent = FakeScreeningReportAgent()

    controller = WorkflowController(
        quality_agent=q_agent,
        classification_agent=c_agent,
        explainability_agent=x_agent,
        screening_report_agent=r_agent,
        output_dir=temp_output_dir,
    )

    result = controller.run_screening(synthetic_image, image_id="synth_skipped")

    assert "DRClassificationAgent" in result.skipped_agents
    assert "ExplainabilityAgent" in result.skipped_agents
    assert result.skipped_agents["DRClassificationAgent"] == "QUALITY_REJECT"
    assert result.skipped_agents["ExplainabilityAgent"] == "CLASSIFICATION_NOT_EXECUTED"


# =========================================================================
# Scenario 16: Quality warnings are preserved across the workflow
# =========================================================================
def test_16_quality_warnings_preserved(synthetic_image: Image.Image, temp_output_dir: Path):
    q_agent = FakeQualityAgent(
        overall_status="BORDERLINE",
        continue_automated_grading=True,
        quality_warnings=["Uneven field illumination warning"],
    )
    c_agent = FakeClassificationAgent(quality_warnings=["Perimeter crop warning"])
    x_agent = FakeExplainabilityAgent()
    r_agent = FakeScreeningReportAgent()

    controller = WorkflowController(
        quality_agent=q_agent,
        classification_agent=c_agent,
        explainability_agent=x_agent,
        screening_report_agent=r_agent,
        output_dir=temp_output_dir,
    )

    result = controller.run_screening(synthetic_image, image_id="synth_warnings")

    assert "Uneven field illumination warning" in result.warnings
    assert "Perimeter crop warning" in result.warnings


# =========================================================================
# Scenario 17: Classification probabilities and confidence remain unchanged
# =========================================================================
def test_17_classification_probabilities_unchanged(synthetic_image: Image.Image, temp_output_dir: Path):
    test_probs = {"0": 0.01, "1": 0.04, "2": 0.05, "3": 0.85, "4": 0.05}
    c_agent = FakeClassificationAgent(
        status="SUCCESS",
        predicted_grade=3,
        confidence=85.0,
        class_probabilities=test_probs,
    )
    controller = WorkflowController(
        quality_agent=FakeQualityAgent(),
        classification_agent=c_agent,
        explainability_agent=FakeExplainabilityAgent(),
        screening_report_agent=FakeScreeningReportAgent(),
        output_dir=temp_output_dir,
    )

    result = controller.run_screening(synthetic_image, image_id="synth_probs")

    assert result.classification_report.class_probabilities == test_probs
    assert result.classification_report.confidence == 85.0
    assert result.classification_report.predicted_grade == 3


# =========================================================================
# Scenario 18: Explanation artifact paths remain unchanged
# =========================================================================
def test_18_explanation_artifact_paths_unchanged(synthetic_image: Image.Image, temp_output_dir: Path):
    x_agent = FakeExplainabilityAgent(status="SUCCESS")
    controller = WorkflowController(
        quality_agent=FakeQualityAgent(),
        classification_agent=FakeClassificationAgent(),
        explainability_agent=x_agent,
        screening_report_agent=FakeScreeningReportAgent(),
        output_dir=temp_output_dir,
    )

    result = controller.run_screening(synthetic_image, image_id="synth_paths")

    assert "synth_paths" in result.explanation_report.attention_map_path
    assert "synth_paths" in result.explanation_report.heatmap_path
    assert "synth_paths" in result.explanation_report.overlay_path


# =========================================================================
# Scenario 19: No specialist agent is accidentally executed twice
# =========================================================================
def test_19_no_agent_executed_twice(synthetic_image: Image.Image, temp_output_dir: Path):
    q_agent = FakeQualityAgent()
    c_agent = FakeClassificationAgent()
    x_agent = FakeExplainabilityAgent()
    r_agent = FakeScreeningReportAgent()

    controller = WorkflowController(
        quality_agent=q_agent,
        classification_agent=c_agent,
        explainability_agent=x_agent,
        screening_report_agent=r_agent,
        output_dir=temp_output_dir,
    )

    _ = controller.run_screening(synthetic_image, image_id="synth_single_run")

    assert q_agent.call_count == 1
    assert c_agent.call_count == 1
    assert x_agent.call_count == 1
    assert r_agent.call_count == 1


# =========================================================================
# Scenario 20: Two separate runs produce distinct workflow IDs
# =========================================================================
def test_20_distinct_workflow_ids_generated(synthetic_image: Image.Image, temp_output_dir: Path):
    controller = WorkflowController(
        quality_agent=FakeQualityAgent(),
        classification_agent=FakeClassificationAgent(),
        explainability_agent=FakeExplainabilityAgent(),
        screening_report_agent=FakeScreeningReportAgent(),
        output_dir=temp_output_dir,
    )

    res1 = controller.run_screening(synthetic_image, image_id="synth_run_1")
    res2 = controller.run_screening(synthetic_image, image_id="synth_run_2")

    assert res1.workflow_id != res2.workflow_id
    assert res1.workflow_id.startswith("wf_")
    assert res2.workflow_id.startswith("wf_")


# =========================================================================
# Scenario 21: Report persistence failure detected -> REPORT_GENERATION_FAILED
# =========================================================================
def test_21_report_persistence_failure_detected(synthetic_image: Image.Image, temp_output_dir: Path):
    """Verifies that disk write failures in ScreeningReportAgent map to REPORT_GENERATION_FAILED
    while preserving all upstream in-memory reports (quality, classification, explanation).
    """
    expected_probs = {"0": 0.02, "1": 0.05, "2": 0.885, "3": 0.03, "4": 0.015}
    q_agent = FakeQualityAgent(overall_status="PASS")
    c_agent = FakeClassificationAgent(
        status="SUCCESS",
        predicted_grade=2,
        predicted_grade_label="Moderate NPDR",
        confidence=88.5,
        class_probabilities=expected_probs,
    )
    x_agent = FakeExplainabilityAgent(status="SUCCESS")
    r_agent = FakeScreeningReportAgent(
        simulate_persistence_failure=True,
        persistence_error_message="File persistence error: simulated disk write failure",
    )

    controller = WorkflowController(
        quality_agent=q_agent,
        classification_agent=c_agent,
        explainability_agent=x_agent,
        screening_report_agent=r_agent,
        output_dir=temp_output_dir,
    )

    result = controller.run_screening(
        synthetic_image,
        image_id="synth_persist_fail",
        save_reports=True,
    )

    # 1. Workflow status and error message
    assert result.workflow_status == WorkflowStatus.REPORT_GENERATION_FAILED.value
    assert result.error_message == "File persistence error: simulated disk write failure"

    # 2. Screening report preserved in memory despite persistence failure
    assert result.screening_report is not None
    assert result.screening_report.json_path is None
    assert result.screening_report.markdown_path is None
    assert result.screening_report.error_message == "File persistence error: simulated disk write failure"

    # 3. Upstream quality report fully preserved
    assert result.quality_report is not None
    assert result.quality_report.overall_status == "PASS"
    assert result.quality_report.blur_status == "SHARP"

    # 4. Upstream classification report fully preserved
    assert result.classification_report is not None
    assert result.classification_report.status == "SUCCESS"
    assert result.classification_report.predicted_grade == 2
    assert result.classification_report.predicted_grade_label == "Moderate NPDR"
    assert result.classification_report.confidence == 88.5
    assert result.classification_report.class_probabilities == expected_probs

    # 5. Upstream explanation report fully preserved
    assert result.explanation_report is not None
    assert result.explanation_report.status == "SUCCESS"

    # 6. Execution trace accurately records persistence failure
    trace_text = result.get_trace_text()
    assert "PERSISTENCE FAILED" in trace_text
    assert "simulated disk write failure" in trace_text


# =========================================================================
# Scenario 22: save_reports=False does not falsely trigger persistence failure
# =========================================================================
def test_22_save_reports_false_preserves_success(synthetic_image: Image.Image, temp_output_dir: Path):
    """Verifies that missing report paths do not trigger failure when save_reports=False."""
    q_agent = FakeQualityAgent(overall_status="PASS")
    c_agent = FakeClassificationAgent(status="SUCCESS", predicted_grade=0, confidence=95.0)
    x_agent = FakeExplainabilityAgent(status="SUCCESS")
    r_agent = FakeScreeningReportAgent(simulate_persistence_failure=False)

    controller = WorkflowController(
        quality_agent=q_agent,
        classification_agent=c_agent,
        explainability_agent=x_agent,
        screening_report_agent=r_agent,
        output_dir=temp_output_dir,
    )

    result = controller.run_screening(
        synthetic_image,
        image_id="synth_no_save",
        save_reports=False,
    )

    assert result.workflow_status == WorkflowStatus.SUCCESS.value
    assert result.error_message is None
    assert result.screening_report is not None
    assert result.screening_report.json_path is None
    assert result.screening_report.markdown_path is None
    assert result.quality_report is not None
    assert result.classification_report is not None
    assert result.explanation_report is not None
