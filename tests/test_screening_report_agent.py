"""Unit tests for RetinaAI ScreeningReportAgent.

Covers all validation, consolidation, confidence reporting, and failure scenarios:
1. All three upstream stages succeed (Quality + Classification + High Confidence).
2. Quality passes with no warnings.
3. Quality is borderline but grading is permitted.
4. Quality rejects the image.
5. Classification fails.
6. Confidence fails while classification succeeds (classification preserved, human review flagged).
7. Confidence is blocked because classification failed.
8. Optional confidence is unavailable (None).
9. LOW confidence flags human review and sets SCREENING_COMPLETED_WITH_WARNINGS.
10. MODERATE confidence flags uncertainty warning.
11. Image IDs do not match across agents.
12. Invalid status combinations (Quality REJECT but Classification SUCCESS).
13. Missing upstream quality report.
14. Correct DR grade labels and confidence score preservation.
15. Five-class probability distribution is preserved.
16. Valid JSON serialization including confidence_result.
17. Valid Markdown generation with Confidence Assessment section and no mandatory XAI overlay.
18. Output files exist and are readable.
19. Unique report filenames are generated and existing reports are not overwritten.
20. Output directory creation works.
21. File-writing errors are handled safely.
22. Report warnings accurately reflect upstream warnings.
23. No clinical referral or treatment recommendation is invented.
24. Original upstream reports remain unchanged after report generation.
"""

import json
from pathlib import Path
import pytest
from unittest.mock import patch

from src.agents.screening_report_agent import ScreeningReportAgent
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
)


@pytest.fixture
def temp_output_dir(tmp_path: Path) -> Path:
    out_dir = tmp_path / "screening_reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


@pytest.fixture
def default_report_agent(temp_output_dir: Path) -> ScreeningReportAgent:
    return ScreeningReportAgent(output_dir=temp_output_dir)


@pytest.fixture
def quality_pass() -> QualityReport:
    return QualityReport(
        image_id="patient_001",
        blur_variance=125.4,
        blur_status="SHARP",
        mean_retinal_intensity=88.5,
        exposure_status="NORMAL_EXPOSURE",
        overall_status="PASS",
        continue_automated_grading=True,
        quality_warnings=[],
        rejection_reason=None,
    )


@pytest.fixture
def quality_borderline() -> QualityReport:
    return QualityReport(
        image_id="patient_001",
        blur_variance=18.2,
        blur_status="BORDERLINE_BLUR",
        mean_retinal_intensity=88.5,
        exposure_status="NORMAL_EXPOSURE",
        overall_status="BORDERLINE",
        continue_automated_grading=True,
        quality_warnings=["Slight retinal blur detected; grade with caution."],
        rejection_reason=None,
    )


@pytest.fixture
def quality_reject() -> QualityReport:
    return QualityReport(
        image_id="patient_001",
        blur_variance=2.0,
        blur_status="EXCESSIVE_BLUR",
        mean_retinal_intensity=12.0,
        exposure_status="SEVERELY_UNDEREXPOSED",
        overall_status="REJECT",
        continue_automated_grading=False,
        quality_warnings=["Severe underexposure", "Excessive motion blur"],
        rejection_reason="Image quality does not meet minimum diagnostic thresholds.",
    )


@pytest.fixture
def classification_success() -> ClassificationReport:
    return ClassificationReport(
        image_id="patient_001",
        status="SUCCESS",
        predicted_grade=2,
        predicted_grade_label="Moderate NPDR",
        confidence=87.65,
        class_probabilities={
            "0": 0.02,
            "1": 0.05,
            "2": 0.8765,
            "3": 0.04,
            "4": 0.0135,
        },
        model_name="vit_tiny_patch16_224.augreg_in21k_ft_in1k",
        model_checkpoint="checkpoints/vit/original/best_model.pth",
        device="cuda",
        quality_status="PASS",
        quality_warnings=[],
        error_message=None,
    )


@pytest.fixture
def confidence_high() -> ConfidenceReport:
    return ConfidenceReport(
        image_id="patient_001",
        status=ConfidenceExecutionStatus.SUCCESS.value,
        predicted_grade=2,
        predicted_grade_label="Moderate NPDR",
        confidence_score=0.8765,
        second_highest_probability=0.05,
        second_highest_grade=1,
        second_highest_grade_label="Mild NPDR",
        confidence_margin=0.8265,
        confidence_status=ConfidenceStatus.HIGH.value,
        requires_human_review=False,
        review_reason="Meets provisional HIGH confidence criteria.",
        thresholds_used={"high_confidence_thresh": 0.85, "high_margin_thresh": 0.50},
    )


@pytest.fixture
def confidence_low() -> ConfidenceReport:
    return ConfidenceReport(
        image_id="patient_001",
        status=ConfidenceExecutionStatus.SUCCESS.value,
        predicted_grade=2,
        predicted_grade_label="Moderate NPDR",
        confidence_score=0.52,
        second_highest_probability=0.38,
        second_highest_grade=1,
        second_highest_grade_label="Mild NPDR",
        confidence_margin=0.14,
        confidence_status=ConfidenceStatus.LOW.value,
        requires_human_review=True,
        review_reason="LOW confidence — maximum softmax probability (52.00%) < 65% and small margin (14.00%). Flagged for human review.",
    )


def test_1_all_agents_succeed_high_confidence(
    default_report_agent: ScreeningReportAgent,
    quality_pass: QualityReport,
    classification_success: ClassificationReport,
    confidence_high: ConfidenceReport,
):
    report = default_report_agent.generate_report(
        quality_report=quality_pass,
        classification_report=classification_success,
        confidence_report=confidence_high,
    )
    assert report.overall_status == ScreeningStatus.SCREENING_COMPLETED.value
    assert report.classification_result.predicted_grade == 2
    assert report.confidence_result.confidence_status == "HIGH"
    assert report.confidence_result.requires_human_review is False
    assert report.error_message is None
    assert len(report.warnings) == 0


def test_2_quality_borderline_permits_grading(
    default_report_agent: ScreeningReportAgent,
    quality_borderline: QualityReport,
    classification_success: ClassificationReport,
    confidence_high: ConfidenceReport,
):
    report = default_report_agent.generate_report(
        quality_report=quality_borderline,
        classification_report=classification_success,
        confidence_report=confidence_high,
    )
    assert report.overall_status == ScreeningStatus.SCREENING_COMPLETED_WITH_WARNINGS.value
    assert any("Slight retinal blur detected" in w for w in report.warnings)


def test_3_quality_rejects_image(
    default_report_agent: ScreeningReportAgent,
    quality_reject: QualityReport,
):
    clf_blocked = ClassificationReport(
        image_id="patient_001",
        status=ClassificationStatus.BLOCKED_BY_QUALITY.value,
        error_message="Blocked by quality",
    )
    report = default_report_agent.generate_report(
        quality_report=quality_reject,
        classification_report=clf_blocked,
        confidence_report=None,
    )
    assert report.overall_status == ScreeningStatus.IMAGE_REJECTED.value
    assert "minimum diagnostic thresholds" in report.error_message


def test_4_classification_fails(
    default_report_agent: ScreeningReportAgent,
    quality_pass: QualityReport,
):
    clf_failed = ClassificationReport(
        image_id="patient_001",
        status=ClassificationStatus.FAILED_CLASSIFICATION.value,
        error_message="Runtime inference out of memory",
    )
    report = default_report_agent.generate_report(
        quality_report=quality_pass,
        classification_report=clf_failed,
        confidence_report=None,
    )
    assert report.overall_status == ScreeningStatus.CLASSIFICATION_FAILED.value
    assert "Runtime inference out of memory" in report.error_message


def test_5_confidence_fails_while_classification_succeeds(
    default_report_agent: ScreeningReportAgent,
    quality_pass: QualityReport,
    classification_success: ClassificationReport,
):
    cf_failed = ConfidenceReport(
        image_id="patient_001",
        status=ConfidenceExecutionStatus.FAILED_CONFIDENCE.value,
        confidence_status=ConfidenceStatus.UNAVAILABLE.value,
        requires_human_review=True,
        error_message="Invalid probability sum",
    )
    report = default_report_agent.generate_report(
        quality_report=quality_pass,
        classification_report=classification_success,
        confidence_report=cf_failed,
    )
    assert report.overall_status == ScreeningStatus.CLASSIFICATION_COMPLETED_CONFIDENCE_UNAVAILABLE.value
    assert report.classification_result.predicted_grade == 2
    assert report.classification_result.confidence == 87.65
    assert any("Confidence assessment unavailable" in w for w in report.warnings)


def test_6_confidence_blocked_because_classification_failed(
    default_report_agent: ScreeningReportAgent,
    quality_pass: QualityReport,
):
    clf_failed = ClassificationReport(
        image_id="patient_001",
        status=ClassificationStatus.FAILED_CLASSIFICATION.value,
        error_message="Model load error",
    )
    cf_blocked = ConfidenceReport(
        image_id="patient_001",
        status=ConfidenceExecutionStatus.BLOCKED_BY_CLASSIFICATION.value,
        error_message="Blocked because classification failed",
    )
    report = default_report_agent.generate_report(
        quality_report=quality_pass,
        classification_report=clf_failed,
        confidence_report=cf_blocked,
    )
    assert report.overall_status == ScreeningStatus.CLASSIFICATION_FAILED.value


def test_7_optional_confidence_unavailable(
    default_report_agent: ScreeningReportAgent,
    quality_pass: QualityReport,
    classification_success: ClassificationReport,
):
    report = default_report_agent.generate_report(
        quality_report=quality_pass,
        classification_report=classification_success,
        confidence_report=None,
    )
    assert report.overall_status == ScreeningStatus.CLASSIFICATION_COMPLETED_CONFIDENCE_UNAVAILABLE.value
    assert any("Confidence assessment" in w for w in report.warnings)


def test_8_low_confidence_flags_human_review_warning(
    default_report_agent: ScreeningReportAgent,
    quality_pass: QualityReport,
    classification_success: ClassificationReport,
    confidence_low: ConfidenceReport,
):
    report = default_report_agent.generate_report(
        quality_report=quality_pass,
        classification_report=classification_success,
        confidence_report=confidence_low,
    )
    assert report.overall_status == ScreeningStatus.SCREENING_COMPLETED_WITH_WARNINGS.value
    assert report.confidence_result.requires_human_review is True
    assert any("Human review flagged" in w for w in report.warnings)


def test_9_moderate_confidence_adds_uncertainty_warning(
    default_report_agent: ScreeningReportAgent,
    quality_pass: QualityReport,
    classification_success: ClassificationReport,
):
    cf_mod = ConfidenceReport(
        image_id="patient_001",
        status=ConfidenceExecutionStatus.SUCCESS.value,
        predicted_grade=2,
        predicted_grade_label="Moderate NPDR",
        confidence_score=0.75,
        second_highest_probability=0.20,
        second_highest_grade=1,
        second_highest_grade_label="Mild NPDR",
        confidence_margin=0.55,
        confidence_status=ConfidenceStatus.MODERATE.value,
        requires_human_review=False,
        review_reason="MODERATE confidence uncertainty — interpret cautiously.",
    )
    report = default_report_agent.generate_report(
        quality_report=quality_pass,
        classification_report=classification_success,
        confidence_report=cf_mod,
    )
    assert report.overall_status == ScreeningStatus.SCREENING_COMPLETED_WITH_WARNINGS.value
    assert any("Moderate confidence uncertainty" in w for w in report.warnings)


def test_10_image_ids_do_not_match(
    default_report_agent: ScreeningReportAgent,
    quality_pass: QualityReport,
):
    clf_mismatched = ClassificationReport(
        image_id="patient_DIFFERENT_999",
        status="SUCCESS",
        predicted_grade=2,
        predicted_grade_label="Moderate NPDR",
        confidence=87.65,
    )
    report = default_report_agent.generate_report(
        quality_report=quality_pass,
        classification_report=clf_mismatched,
    )
    assert report.overall_status == ScreeningStatus.SCREENING_FAILED.value
    assert "Cross-agent image ID mismatch" in report.error_message


def test_11_invalid_status_combination(
    default_report_agent: ScreeningReportAgent,
    quality_reject: QualityReport,
    classification_success: ClassificationReport,
):
    report = default_report_agent.generate_report(
        quality_report=quality_reject,
        classification_report=classification_success,
    )
    assert report.overall_status == ScreeningStatus.SCREENING_FAILED.value
    assert "Inconsistent pipeline state" in report.error_message


def test_12_missing_upstream_quality_report(
    default_report_agent: ScreeningReportAgent,
    classification_success: ClassificationReport,
):
    report = default_report_agent.generate_report(
        quality_report=None,
        classification_report=classification_success,
    )
    assert report.overall_status == ScreeningStatus.SCREENING_FAILED.value
    assert "Quality assessment report is missing" in report.error_message


def test_13_valid_json_serialization_includes_confidence(
    default_report_agent: ScreeningReportAgent,
    quality_pass: QualityReport,
    classification_success: ClassificationReport,
    confidence_high: ConfidenceReport,
):
    report = default_report_agent.generate_report(
        quality_report=quality_pass,
        classification_report=classification_success,
        confidence_report=confidence_high,
    )
    json_str = default_report_agent.render_json(report)
    parsed = json.loads(json_str)
    assert parsed["report_id"] == report.report_id
    assert parsed["overall_status"] == ScreeningStatus.SCREENING_COMPLETED.value
    assert parsed["classification_result"]["predicted_grade"] == 2
    assert parsed["confidence_result"]["confidence_score"] == pytest.approx(0.8765)
    assert parsed["confidence_result"]["second_highest_probability"] == pytest.approx(0.05)
    assert parsed["confidence_result"]["confidence_margin"] == pytest.approx(0.8265)
    assert parsed["confidence_result"]["confidence_status"] == "HIGH"
    assert parsed["confidence_result"]["requires_human_review"] is False


def test_14_valid_markdown_generation_has_confidence_and_no_xai(
    default_report_agent: ScreeningReportAgent,
    quality_pass: QualityReport,
    classification_success: ClassificationReport,
    confidence_low: ConfidenceReport,
):
    report = default_report_agent.generate_report(
        quality_report=quality_pass,
        classification_report=classification_success,
        confidence_report=confidence_low,
    )
    md_str = default_report_agent.render_markdown(report)
    assert "# RetinaAI - Retinal Screening Report" in md_str
    assert "## 1. Executive Screening Outcome" in md_str
    assert "## 2. Image Quality Assessment" in md_str
    assert "## 3. Diabetic Retinopathy Classification" in md_str
    assert "## 4. Confidence Assessment & Uncertainty Analysis" in md_str
    assert "## 5. Traceability & System Warnings" in md_str
    assert "## 6. Limitations & Regulatory Disclaimer" in md_str
    assert "Confidence Status:** **`LOW`**" in md_str
    assert "Human Review Flag (`requires_human_review`):** **`YES`**" in md_str
    assert "52.00%" in md_str
    assert "38.00%" in md_str
    assert "14.00%" in md_str
    assert "Visual Explainability" not in md_str


def test_15_output_files_and_metadata_ledger_created(
    default_report_agent: ScreeningReportAgent,
    quality_pass: QualityReport,
    classification_success: ClassificationReport,
    confidence_high: ConfidenceReport,
    temp_output_dir: Path,
):
    report = default_report_agent.generate_report(
        quality_report=quality_pass,
        classification_report=classification_success,
        confidence_report=confidence_high,
        save_outputs=True,
    )
    assert report.json_path is not None and Path(report.json_path).is_file()
    assert report.markdown_path is not None and Path(report.markdown_path).is_file()

    ledger_path = temp_output_dir / "report_metadata.json"
    assert ledger_path.is_file()
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    entry = ledger["reports"][report.report_id]
    assert entry["confidence_status"] == "HIGH"
    assert entry["requires_human_review"] is False


def test_16_unique_filenames_and_non_overwrite(
    default_report_agent: ScreeningReportAgent,
    quality_pass: QualityReport,
    classification_success: ClassificationReport,
    confidence_high: ConfidenceReport,
):
    r1 = default_report_agent.generate_report(quality_pass, classification_success, confidence_high, save_outputs=True)
    r2 = default_report_agent.generate_report(quality_pass, classification_success, confidence_high, save_outputs=True)
    assert r1.report_id != r2.report_id
    assert r1.json_path != r2.json_path
    assert Path(r1.json_path).exists() and Path(r2.json_path).exists()


def test_17_file_writing_errors_handled_safely(
    default_report_agent: ScreeningReportAgent,
    quality_pass: QualityReport,
    classification_success: ClassificationReport,
    confidence_high: ConfidenceReport,
):
    with patch.object(default_report_agent, "save_report", side_effect=OSError("Disk write permission denied")):
        report = default_report_agent.generate_report(
            quality_pass, classification_success, confidence_high, save_outputs=True
        )
        assert report.json_path is None
        assert report.markdown_path is None
        assert "Disk write permission denied" in report.error_message


def test_18_no_clinical_referral_or_treatment_invented(
    default_report_agent: ScreeningReportAgent,
    quality_pass: QualityReport,
    classification_success: ClassificationReport,
    confidence_low: ConfidenceReport,
):
    report = default_report_agent.generate_report(quality_pass, classification_success, confidence_low)
    md = default_report_agent.render_markdown(report).lower()
    for term in [
        "refer to ophthalmologist within",
        "urgent referral",
        "routine follow-up in",
        "laser photocoagulation recommended",
        "anti-vegf injection",
        "prescribe",
        "treatment regimen",
    ]:
        assert term not in md


def test_19_upstream_reports_remain_unchanged(
    default_report_agent: ScreeningReportAgent,
    quality_pass: QualityReport,
    classification_success: ClassificationReport,
    confidence_high: ConfidenceReport,
):
    orig_q = quality_pass.to_dict()
    orig_c = classification_success.to_dict()
    orig_cf = confidence_high.to_dict()

    _ = default_report_agent.generate_report(quality_pass, classification_success, confidence_high, save_outputs=True)

    assert quality_pass.to_dict() == orig_q
    assert classification_success.to_dict() == orig_c
    assert confidence_high.to_dict() == orig_cf
