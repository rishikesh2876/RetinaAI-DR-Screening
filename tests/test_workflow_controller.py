"""Unit tests for RetinaAI Central Workflow Controller (Four-Agent Pipeline).

Verifies end-to-end orchestration across the four active specialist agents:
1. ImageQualityAgent
2. DRClassificationAgent
3. ConfidenceAgent
4. ScreeningReportAgent

Uses pure synthetic images and injected test doubles (fakes/stubs) — zero ViT checkpoints,
zero GPU tensor operations, and zero ExplainabilityAgent execution in the active pipeline.
"""

from pathlib import Path
from typing import Optional, List, Dict, Any
import numpy as np
from PIL import Image
import pytest

from src.agents.confidence_agent import ConfidenceAgent
from src.orchestration.workflow_controller import WorkflowController
from src.schemas.agent_schemas import (
    QualityReport,
    ClassificationReport,
    ConfidenceReport,
    ScreeningReport,
    OverallQualityStatus,
    ClassificationStatus,
    ConfidenceExecutionStatus,
    ConfidenceStatus,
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
            blur_variance=120.0 if self.overall_status == "PASS" else 2.5,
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


class FakeConfidenceAgent:
    def __init__(
        self,
        status: str = "SUCCESS",
        confidence_status: str = "HIGH",
        requires_human_review: Optional[bool] = None,
        confidence_score: float = 0.885,
        second_highest_probability: float = 0.05,
        confidence_margin: float = 0.835,
        review_reason: Optional[str] = None,
        error_message: Optional[str] = None,
        should_raise: bool = False,
    ) -> None:
        self.status = status
        self.confidence_status = confidence_status
        self.requires_human_review = (
            requires_human_review
            if requires_human_review is not None
            else (confidence_status == "LOW" or status != "SUCCESS")
        )
        self.confidence_score = confidence_score
        self.second_highest_probability = second_highest_probability
        self.confidence_margin = confidence_margin
        self.review_reason = review_reason or f"Simulated {confidence_status} confidence assessment."
        self.error_message = error_message
        self.should_raise = should_raise
        self.call_count = 0
        self.received_image_id: Optional[str] = None
        self.received_classification_report: Optional[ClassificationReport] = None

    def evaluate_confidence(
        self,
        classification_report: ClassificationReport,
        image_id: Optional[str] = None,
    ) -> ConfidenceReport:
        self.call_count += 1
        self.received_image_id = image_id
        self.received_classification_report = classification_report
        if self.should_raise:
            raise RuntimeError("FakeConfidenceAgent simulated probability parser failure")
        res_id = image_id or classification_report.image_id
        if self.status != "SUCCESS":
            return ConfidenceReport(
                image_id=res_id,
                status=self.status,
                predicted_grade=classification_report.predicted_grade,
                predicted_grade_label=classification_report.predicted_grade_label,
                confidence_status=ConfidenceStatus.UNAVAILABLE.value,
                requires_human_review=True,
                review_reason="Confidence failed; human review required.",
                error_message=self.error_message or "Simulated confidence failure",
            )
        return ConfidenceReport(
            image_id=res_id,
            status=self.status,
            predicted_grade=classification_report.predicted_grade,
            predicted_grade_label=classification_report.predicted_grade_label,
            confidence_score=self.confidence_score,
            second_highest_probability=self.second_highest_probability,
            second_highest_grade=1,
            second_highest_grade_label="Mild NPDR",
            confidence_margin=self.confidence_margin,
            confidence_status=self.confidence_status,
            requires_human_review=self.requires_human_review,
            review_reason=self.review_reason,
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
        self.received_confidence_report: Optional[ConfidenceReport] = None

    def generate_report(
        self,
        quality_report: Optional[QualityReport],
        classification_report: Optional[ClassificationReport],
        confidence_report: Optional[ConfidenceReport] = None,
        image_id: Optional[str] = None,
        save_outputs: bool = True,
    ) -> ScreeningReport:
        self.call_count += 1
        self.received_image_id = image_id
        self.received_quality_report = quality_report
        self.received_classification_report = classification_report
        self.received_confidence_report = confidence_report
        if self.should_raise:
            raise RuntimeError("FakeScreeningReportAgent simulated disk failure")

        res_id = image_id or (quality_report.image_id if quality_report else "unknown")

        if quality_report is None:
            ov_status = ScreeningStatus.SCREENING_FAILED.value
        elif not quality_report.continue_automated_grading:
            ov_status = ScreeningStatus.IMAGE_REJECTED.value
        elif classification_report is None or classification_report.status != "SUCCESS":
            ov_status = ScreeningStatus.CLASSIFICATION_FAILED.value
        elif confidence_report is None or confidence_report.status != "SUCCESS":
            ov_status = ScreeningStatus.CLASSIFICATION_COMPLETED_CONFIDENCE_UNAVAILABLE.value
        elif (
            quality_report.overall_status == "BORDERLINE"
            or len(quality_report.quality_warnings) > 0
            or confidence_report.confidence_status in ("LOW", "MODERATE")
            or confidence_report.requires_human_review
        ):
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
            created_at="2026-11-30T12:00:00Z",
            overall_status=ov_status,
            quality_assessment=quality_report,
            classification_result=classification_report,
            confidence_result=confidence_report,
            warnings=list(quality_report.quality_warnings) if quality_report else [],
            json_path=json_path,
            markdown_path=markdown_path,
            error_message=err_msg,
        )


# =========================================================================
# Fixtures
# =========================================================================
@pytest.fixture
def synthetic_image() -> Image.Image:
    arr = np.linspace(0, 255, 64 * 64 * 3, dtype=np.uint8).reshape((64, 64, 3))
    return Image.fromarray(arr, mode="RGB")


@pytest.fixture
def temp_output_dir(tmp_path: Path) -> Path:
    return tmp_path / "workflow_test_output"


# =========================================================================
# Workflow Orchestration Scenarios
# =========================================================================
def test_1_full_workflow_success_four_agents(synthetic_image: Image.Image, temp_output_dir: Path):
    q_agent = FakeQualityAgent(overall_status="PASS")
    c_agent = FakeClassificationAgent(status="SUCCESS")
    cf_agent = FakeConfidenceAgent(status="SUCCESS", confidence_status="HIGH", requires_human_review=False)
    r_agent = FakeScreeningReportAgent()

    controller = WorkflowController(
        quality_agent=q_agent,
        classification_agent=c_agent,
        confidence_agent=cf_agent,
        screening_report_agent=r_agent,
        output_dir=temp_output_dir,
    )

    result = controller.run_screening(synthetic_image, image_id="synth_001")

    assert result.workflow_status == WorkflowStatus.SUCCESS.value
    assert result.screening_report.overall_status == ScreeningStatus.SCREENING_COMPLETED.value
    assert q_agent.call_count == 1
    assert c_agent.call_count == 1
    assert cf_agent.call_count == 1
    assert r_agent.call_count == 1
    assert len(result.skipped_agents) == 0
    assert result.executed_agents == [
        "ImageQualityAgent",
        "DRClassificationAgent",
        "ConfidenceAgent",
        "ScreeningReportAgent",
    ]
    assert "ExplainabilityAgent" not in result.executed_agents


def test_2_quality_borderline_warnings_preserved(synthetic_image: Image.Image, temp_output_dir: Path):
    q_agent = FakeQualityAgent(
        overall_status="BORDERLINE",
        continue_automated_grading=True,
        quality_warnings=["Edge artifact present."],
    )
    c_agent = FakeClassificationAgent(status="SUCCESS")
    cf_agent = FakeConfidenceAgent(status="SUCCESS", confidence_status="HIGH")
    r_agent = FakeScreeningReportAgent()

    controller = WorkflowController(q_agent, c_agent, cf_agent, r_agent, output_dir=temp_output_dir)
    result = controller.run_screening(synthetic_image, image_id="synth_borderline")

    assert result.workflow_status == WorkflowStatus.SUCCESS_WITH_WARNINGS.value
    assert result.screening_report.overall_status == ScreeningStatus.SCREENING_COMPLETED_WITH_WARNINGS.value
    assert "Edge artifact present." in result.warnings
    assert cf_agent.call_count == 1


def test_3_quality_reject_skips_classification_and_confidence(synthetic_image: Image.Image, temp_output_dir: Path):
    q_agent = FakeQualityAgent(
        overall_status="REJECT",
        continue_automated_grading=False,
        rejection_reason="Excessive blur detected.",
    )
    c_agent = FakeClassificationAgent()
    cf_agent = FakeConfidenceAgent()
    r_agent = FakeScreeningReportAgent()

    controller = WorkflowController(q_agent, c_agent, cf_agent, r_agent, output_dir=temp_output_dir)
    result = controller.run_screening(synthetic_image, image_id="synth_rejected")

    assert result.workflow_status == WorkflowStatus.IMAGE_REJECTED.value
    assert result.screening_report.overall_status == ScreeningStatus.IMAGE_REJECTED.value
    assert q_agent.call_count == 1
    assert c_agent.call_count == 0
    assert cf_agent.call_count == 0
    assert r_agent.call_count == 1
    assert result.skipped_agents["DRClassificationAgent"] == "QUALITY_REJECT"
    assert result.skipped_agents["ConfidenceAgent"] == "CLASSIFICATION_NOT_EXECUTED"


def test_4_quality_invalid_input_skips_downstream(synthetic_image: Image.Image, temp_output_dir: Path):
    q_agent = FakeQualityAgent(
        overall_status="INVALID_INPUT",
        continue_automated_grading=False,
        rejection_reason="Non-fundus or corrupt image file.",
    )
    c_agent = FakeClassificationAgent()
    cf_agent = FakeConfidenceAgent()
    r_agent = FakeScreeningReportAgent()

    controller = WorkflowController(q_agent, c_agent, cf_agent, r_agent, output_dir=temp_output_dir)
    result = controller.run_screening(synthetic_image, image_id="synth_invalid")

    assert result.workflow_status == WorkflowStatus.IMAGE_REJECTED.value
    assert c_agent.call_count == 0
    assert cf_agent.call_count == 0
    assert result.skipped_agents["DRClassificationAgent"] == "QUALITY_INVALID_INPUT"


def test_5_classification_failure_skips_confidence(synthetic_image: Image.Image, temp_output_dir: Path):
    q_agent = FakeQualityAgent(overall_status="PASS")
    c_agent = FakeClassificationAgent(status="FAILED_CLASSIFICATION", error_message="Feature dimension mismatch.")
    cf_agent = FakeConfidenceAgent()
    r_agent = FakeScreeningReportAgent()

    controller = WorkflowController(q_agent, c_agent, cf_agent, r_agent, output_dir=temp_output_dir)
    result = controller.run_screening(synthetic_image, image_id="synth_clf_fail")

    assert result.workflow_status == WorkflowStatus.CLASSIFICATION_FAILED.value
    assert c_agent.call_count == 1
    assert cf_agent.call_count == 0
    assert r_agent.call_count == 1
    assert result.skipped_agents["ConfidenceAgent"] == "CLASSIFICATION_FAILED_CLASSIFICATION"


def test_6_confidence_failure_preserves_classification_and_flags_review(
    synthetic_image: Image.Image, temp_output_dir: Path
):
    q_agent = FakeQualityAgent(overall_status="PASS")
    c_agent = FakeClassificationAgent(status="SUCCESS", predicted_grade=3, confidence=91.2)
    cf_agent = FakeConfidenceAgent(status="FAILED_CONFIDENCE", error_message="Probability sum invalid.")
    r_agent = FakeScreeningReportAgent()

    controller = WorkflowController(q_agent, c_agent, cf_agent, r_agent, output_dir=temp_output_dir)
    result = controller.run_screening(synthetic_image, image_id="synth_cf_fail")

    assert result.workflow_status == WorkflowStatus.PARTIAL_SUCCESS.value
    assert result.classification_report.predicted_grade == 3
    assert result.confidence_report.confidence_status == ConfidenceStatus.UNAVAILABLE.value
    assert result.confidence_report.confidence_status != ConfidenceStatus.HIGH.value
    assert result.confidence_report.requires_human_review is True


def test_7_confidence_agent_exception_handled_safely_never_high(
    synthetic_image: Image.Image, temp_output_dir: Path
):
    q_agent = FakeQualityAgent(overall_status="PASS")
    c_agent = FakeClassificationAgent(status="SUCCESS", predicted_grade=1)
    cf_agent = FakeConfidenceAgent(should_raise=True)
    r_agent = FakeScreeningReportAgent()

    controller = WorkflowController(q_agent, c_agent, cf_agent, r_agent, output_dir=temp_output_dir)
    result = controller.run_screening(synthetic_image, image_id="synth_cf_crash")

    assert result.workflow_status == WorkflowStatus.PARTIAL_SUCCESS.value
    assert result.classification_report.predicted_grade == 1
    assert result.confidence_report is not None
    assert result.confidence_report.status == ConfidenceExecutionStatus.FAILED_CONFIDENCE.value
    assert result.confidence_report.confidence_status == ConfidenceStatus.UNAVAILABLE.value
    assert result.confidence_report.confidence_status != ConfidenceStatus.HIGH.value
    assert result.confidence_report.requires_human_review is True
    assert any("ConfidenceAgent raised exception" in w for w in result.warnings)


def test_8_low_confidence_sets_review_and_warnings(synthetic_image: Image.Image, temp_output_dir: Path):
    q_agent = FakeQualityAgent(overall_status="PASS")
    c_agent = FakeClassificationAgent(
        status="SUCCESS",
        predicted_grade=2,
        confidence=55.0,
        class_probabilities={"0": 0.05, "1": 0.35, "2": 0.55, "3": 0.03, "4": 0.02},
    )
    # Use real ConfidenceAgent!
    cf_agent = ConfidenceAgent()
    r_agent = FakeScreeningReportAgent()

    controller = WorkflowController(q_agent, c_agent, cf_agent, r_agent, output_dir=temp_output_dir)
    result = controller.run_screening(synthetic_image, image_id="synth_low_conf")

    assert result.workflow_status == WorkflowStatus.SUCCESS_WITH_WARNINGS.value
    assert result.confidence_report.confidence_status == ConfidenceStatus.LOW.value
    assert result.confidence_report.requires_human_review is True
    assert result.confidence_report.confidence_margin == pytest.approx(0.20)
    assert any("Human review required" in w for w in result.warnings)


def test_9_moderate_confidence_indicates_uncertainty(synthetic_image: Image.Image, temp_output_dir: Path):
    q_agent = FakeQualityAgent(overall_status="PASS")
    c_agent = FakeClassificationAgent(
        status="SUCCESS",
        predicted_grade=2,
        confidence=74.0,
        class_probabilities={"0": 0.03, "1": 0.20, "2": 0.74, "3": 0.02, "4": 0.01},
    )
    cf_agent = ConfidenceAgent()
    r_agent = FakeScreeningReportAgent()

    controller = WorkflowController(q_agent, c_agent, cf_agent, r_agent, output_dir=temp_output_dir)
    result = controller.run_screening(synthetic_image, image_id="synth_mod_conf")

    assert result.workflow_status == WorkflowStatus.SUCCESS_WITH_WARNINGS.value
    assert result.confidence_report.confidence_status == ConfidenceStatus.MODERATE.value
    assert result.confidence_report.requires_human_review is False
    assert any("Moderate confidence uncertainty" in w for w in result.warnings)


def test_10_quality_and_classification_exceptions_skip_confidence(
    synthetic_image: Image.Image, temp_output_dir: Path
):
    cf_agent = FakeConfidenceAgent()
    ctrl1 = WorkflowController(
        quality_agent=FakeQualityAgent(should_raise=True),
        classification_agent=FakeClassificationAgent(),
        confidence_agent=cf_agent,
        screening_report_agent=FakeScreeningReportAgent(),
        output_dir=temp_output_dir,
    )
    res1 = ctrl1.run_screening(synthetic_image, image_id="q_crash")
    assert res1.workflow_status == WorkflowStatus.WORKFLOW_FAILED.value
    assert cf_agent.call_count == 0

    ctrl2 = WorkflowController(
        quality_agent=FakeQualityAgent(overall_status="PASS"),
        classification_agent=FakeClassificationAgent(should_raise=True),
        confidence_agent=cf_agent,
        screening_report_agent=FakeScreeningReportAgent(),
        output_dir=temp_output_dir,
    )
    res2 = ctrl2.run_screening(synthetic_image, image_id="c_crash")
    assert res2.workflow_status == WorkflowStatus.WORKFLOW_FAILED.value
    assert cf_agent.call_count == 0


def test_11_report_persistence_failure_preserves_all_upstream_including_confidence(
    synthetic_image: Image.Image, temp_output_dir: Path
):
    q_agent = FakeQualityAgent(overall_status="PASS")
    c_agent = FakeClassificationAgent(status="SUCCESS", predicted_grade=2, confidence=88.5)
    cf_agent = ConfidenceAgent()
    r_agent = FakeScreeningReportAgent(
        simulate_persistence_failure=True,
        persistence_error_message="File persistence error: simulated disk write failure",
    )

    controller = WorkflowController(q_agent, c_agent, cf_agent, r_agent, output_dir=temp_output_dir)
    result = controller.run_screening(synthetic_image, image_id="synth_persist_fail", save_reports=True)

    assert result.workflow_status == WorkflowStatus.REPORT_GENERATION_FAILED.value
    assert result.quality_report.overall_status == "PASS"
    assert result.classification_report.predicted_grade == 2
    assert result.confidence_report.confidence_status == ConfidenceStatus.HIGH.value
    assert result.confidence_report.confidence_margin == pytest.approx(0.835)


def test_12_execution_sequence_and_id_propagation(synthetic_image: Image.Image, temp_output_dir: Path):
    q_agent = FakeQualityAgent()
    c_agent = FakeClassificationAgent()
    cf_agent = FakeConfidenceAgent()
    r_agent = FakeScreeningReportAgent()

    controller = WorkflowController(q_agent, c_agent, cf_agent, r_agent, output_dir=temp_output_dir)
    result = controller.run_screening(synthetic_image, image_id="patient_SYNTHETIC_XYZ")

    assert result.image_id == "patient_SYNTHETIC_XYZ"
    assert q_agent.received_image_id == "patient_SYNTHETIC_XYZ"
    assert c_agent.received_image_id == "patient_SYNTHETIC_XYZ"
    assert cf_agent.received_image_id == "patient_SYNTHETIC_XYZ"
    assert r_agent.received_image_id == "patient_SYNTHETIC_XYZ"

    trace = result.get_trace_text()
    assert "1. Image Quality Agent: EXECUTED" in trace
    assert "2. DR Classification Agent: EXECUTED" in trace
    assert "3. Confidence Agent: EXECUTED" in trace
    assert "4. Screening Report Agent: EXECUTED" in trace
    assert "Explainability" not in trace
