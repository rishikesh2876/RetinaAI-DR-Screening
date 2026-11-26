"""Unit tests for RetinaAI ScreeningReportAgent.

Covers the 25 required validation and failure scenarios:
1. All three agents succeed.
2. Quality passes with no warnings.
3. Quality is borderline but grading is permitted.
4. Quality rejects the image.
5. Classification fails.
6. Explanation fails while classification succeeds.
7. Explanation is blocked because classification failed.
8. Optional explanation is unavailable.
9. Image IDs do not match.
10. Invalid status combinations.
11. Missing upstream report.
12. Correct DR grade labels.
13. Correct preservation of classification confidence.
14. Five-class probability distribution is preserved.
15. Valid JSON serialization.
16. Valid Markdown generation.
17. Output files exist and are readable.
18. Unique report filenames are generated.
19. Existing reports are not overwritten.
20. Output directory creation works.
21. File-writing errors are handled safely.
22. Report warnings accurately reflect upstream warnings.
23. No clinical referral or treatment recommendation is invented.
24. Explanation artifact paths are preserved correctly.
25. Original upstream reports remain unchanged after report generation.
"""

import json
from pathlib import Path
import pytest
from unittest.mock import patch, mock_open

from src.agents.screening_report_agent import ScreeningReportAgent
from src.schemas.agent_schemas import (
    QualityReport,
    ClassificationReport,
    ExplanationReport,
    ScreeningReport,
    OverallQualityStatus,
    ClassificationStatus,
    ExplanationStatus,
    ScreeningStatus,
)


@pytest.fixture
def temp_output_dir(tmp_path: Path) -> Path:
    """Fixture providing an isolated temporary directory for report outputs."""
    out_dir = tmp_path / "screening_reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


@pytest.fixture
def default_report_agent(temp_output_dir: Path) -> ScreeningReportAgent:
    """Fixture providing a ScreeningReportAgent configured with temp output directory."""
    return ScreeningReportAgent(output_dir=temp_output_dir)


@pytest.fixture
def quality_pass() -> QualityReport:
    """Standard passing QualityReport."""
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
    """Borderline QualityReport where automated grading is permitted."""
    return QualityReport(
        image_id="patient_001",
        blur_variance=78.2,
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
    """Rejected QualityReport where automated grading is blocked."""
    return QualityReport(
        image_id="patient_001",
        blur_variance=25.0,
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
    """Successful DR ClassificationReport."""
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
def explanation_success() -> ExplanationReport:
    """Successful Attention Rollout ExplanationReport."""
    return ExplanationReport(
        image_id="patient_001",
        status="SUCCESS",
        predicted_grade=2,
        predicted_grade_label="Moderate NPDR",
        confidence=87.65,
        attention_map_path="outputs/agentic/explanations/individual/patient_001/attention_map.png",
        heatmap_path="outputs/agentic/explanations/individual/patient_001/heatmap.png",
        overlay_path="outputs/agentic/explanations/individual/patient_001/overlay.png",
        model_name="vit_tiny_patch16_224.augreg_in21k_ft_in1k",
        model_checkpoint="checkpoints/vit/original/best_model.pth",
        method="Attention Rollout",
        execution_device="cuda",
        error_message=None,
    )


# =========================================================================
# Scenario 1: All three agents succeed
# =========================================================================
def test_1_all_three_agents_succeed(
    default_report_agent: ScreeningReportAgent,
    quality_pass: QualityReport,
    classification_success: ClassificationReport,
    explanation_success: ExplanationReport,
):
    report = default_report_agent.generate_report(
        quality_report=quality_pass,
        classification_report=classification_success,
        explanation_report=explanation_success,
    )
    assert report.overall_status == ScreeningStatus.SCREENING_COMPLETED.value
    assert report.classification_result.predicted_grade == 2
    assert report.classification_result.confidence == 87.65
    assert report.explainability_result.status == "SUCCESS"
    assert report.error_message is None


# =========================================================================
# Scenario 2: Quality passes with no warnings
# =========================================================================
def test_2_quality_passes_with_no_warnings(
    default_report_agent: ScreeningReportAgent,
    quality_pass: QualityReport,
    classification_success: ClassificationReport,
    explanation_success: ExplanationReport,
):
    report = default_report_agent.generate_report(
        quality_report=quality_pass,
        classification_report=classification_success,
        explanation_report=explanation_success,
    )
    assert report.overall_status == ScreeningStatus.SCREENING_COMPLETED.value
    assert len(report.warnings) == 0


# =========================================================================
# Scenario 3: Quality is borderline but grading is permitted
# =========================================================================
def test_3_quality_borderline_permits_grading(
    default_report_agent: ScreeningReportAgent,
    quality_borderline: QualityReport,
    classification_success: ClassificationReport,
    explanation_success: ExplanationReport,
):
    report = default_report_agent.generate_report(
        quality_report=quality_borderline,
        classification_report=classification_success,
        explanation_report=explanation_success,
    )
    assert report.overall_status == ScreeningStatus.SCREENING_COMPLETED_WITH_WARNINGS.value
    assert len(report.warnings) > 0
    assert "Slight retinal blur detected" in report.warnings[0]


# =========================================================================
# Scenario 4: Quality rejects the image
# =========================================================================
def test_4_quality_rejects_image(
    default_report_agent: ScreeningReportAgent,
    quality_reject: QualityReport,
):
    # Upstream classification is blocked by quality
    clf_blocked = ClassificationReport(
        image_id="patient_001",
        status=ClassificationStatus.BLOCKED_BY_QUALITY.value,
        error_message="Blocked by quality",
    )
    report = default_report_agent.generate_report(
        quality_report=quality_reject,
        classification_report=clf_blocked,
        explanation_report=None,
    )
    assert report.overall_status == ScreeningStatus.IMAGE_REJECTED.value
    assert "minimum diagnostic thresholds" in report.error_message


# =========================================================================
# Scenario 5: Classification fails
# =========================================================================
def test_5_classification_fails(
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
        explanation_report=None,
    )
    assert report.overall_status == ScreeningStatus.CLASSIFICATION_FAILED.value
    assert "Runtime inference out of memory" in report.error_message


# =========================================================================
# Scenario 6: Explanation fails while classification succeeds
# =========================================================================
def test_6_explanation_fails_while_classification_succeeds(
    default_report_agent: ScreeningReportAgent,
    quality_pass: QualityReport,
    classification_success: ClassificationReport,
):
    xai_failed = ExplanationReport(
        image_id="patient_001",
        status=ExplanationStatus.FAILED_EXPLANATION.value,
        predicted_grade=2,
        predicted_grade_label="Moderate NPDR",
        confidence=87.65,
        error_message="CUDA kernel failure during rollout",
    )
    report = default_report_agent.generate_report(
        quality_report=quality_pass,
        classification_report=classification_success,
        explanation_report=xai_failed,
    )
    assert report.overall_status == ScreeningStatus.CLASSIFICATION_COMPLETED_EXPLANATION_UNAVAILABLE.value
    assert report.classification_result.predicted_grade == 2
    assert report.classification_result.confidence == 87.65
    assert any("Visual explanation unavailable" in w for w in report.warnings)


# =========================================================================
# Scenario 7: Explanation is blocked because classification failed
# =========================================================================
def test_7_explanation_blocked_because_classification_failed(
    default_report_agent: ScreeningReportAgent,
    quality_pass: QualityReport,
):
    clf_failed = ClassificationReport(
        image_id="patient_001",
        status=ClassificationStatus.FAILED_CLASSIFICATION.value,
        error_message="Model load error",
    )
    xai_blocked = ExplanationReport(
        image_id="patient_001",
        status=ExplanationStatus.BLOCKED_BY_CLASSIFICATION.value,
        error_message="Blocked because classification failed",
    )
    report = default_report_agent.generate_report(
        quality_report=quality_pass,
        classification_report=clf_failed,
        explanation_report=xai_blocked,
    )
    assert report.overall_status == ScreeningStatus.CLASSIFICATION_FAILED.value


# =========================================================================
# Scenario 8: Optional explanation is unavailable (None)
# =========================================================================
def test_8_optional_explanation_unavailable(
    default_report_agent: ScreeningReportAgent,
    quality_pass: QualityReport,
    classification_success: ClassificationReport,
):
    report = default_report_agent.generate_report(
        quality_report=quality_pass,
        classification_report=classification_success,
        explanation_report=None,
    )
    assert report.overall_status == ScreeningStatus.CLASSIFICATION_COMPLETED_EXPLANATION_UNAVAILABLE.value
    assert any("Visual explanation" in w for w in report.warnings)


# =========================================================================
# Scenario 9: Image IDs do not match across agents
# =========================================================================
def test_9_image_ids_do_not_match(
    default_report_agent: ScreeningReportAgent,
    quality_pass: QualityReport,
    classification_success: ClassificationReport,
):
    # Mutate a copy to have different image_id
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


# =========================================================================
# Scenario 10: Invalid status combinations (Quality REJECT but Classification SUCCESS)
# =========================================================================
def test_10_invalid_status_combination(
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


# =========================================================================
# Scenario 11: Missing upstream report
# =========================================================================
def test_11_missing_upstream_report(
    default_report_agent: ScreeningReportAgent,
    classification_success: ClassificationReport,
):
    report = default_report_agent.generate_report(
        quality_report=None,
        classification_report=classification_success,
    )
    assert report.overall_status == ScreeningStatus.SCREENING_FAILED.value
    assert "Quality assessment report is missing" in report.error_message


# =========================================================================
# Scenario 12: Correct DR grade labels
# =========================================================================
def test_12_correct_dr_grade_labels(
    default_report_agent: ScreeningReportAgent,
    quality_pass: QualityReport,
):
    grade_mapping = {
        0: "No DR",
        1: "Mild NPDR",
        2: "Moderate NPDR",
        3: "Severe NPDR",
        4: "Proliferative DR",
    }
    for grade, expected_label in grade_mapping.items():
        clf = ClassificationReport(
            image_id="patient_001",
            status="SUCCESS",
            predicted_grade=grade,
            predicted_grade_label=expected_label,
            confidence=90.0,
        )
        report = default_report_agent.generate_report(
            quality_report=quality_pass,
            classification_report=clf,
            save_outputs=False,
        )
        assert report.classification_result.predicted_grade == grade
        assert report.classification_result.predicted_grade_label == expected_label


# =========================================================================
# Scenario 13: Correct preservation of classification confidence
# =========================================================================
def test_13_correct_preservation_of_classification_confidence(
    default_report_agent: ScreeningReportAgent,
    quality_pass: QualityReport,
    classification_success: ClassificationReport,
):
    report = default_report_agent.generate_report(
        quality_report=quality_pass,
        classification_report=classification_success,
        save_outputs=False,
    )
    assert report.classification_result.confidence == 87.65
    assert report.classification_result.confidence_score == pytest.approx(0.8765)


# =========================================================================
# Scenario 14: Five-class probability distribution is preserved
# =========================================================================
def test_14_five_class_probability_distribution_preserved(
    default_report_agent: ScreeningReportAgent,
    quality_pass: QualityReport,
    classification_success: ClassificationReport,
):
    report = default_report_agent.generate_report(
        quality_report=quality_pass,
        classification_report=classification_success,
        save_outputs=False,
    )
    probs = report.classification_result.class_probabilities
    assert len(probs) == 5
    assert probs["2"] == 0.8765
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-3)


# =========================================================================
# Scenario 15: Valid JSON serialization
# =========================================================================
def test_15_valid_json_serialization(
    default_report_agent: ScreeningReportAgent,
    quality_pass: QualityReport,
    classification_success: ClassificationReport,
    explanation_success: ExplanationReport,
):
    report = default_report_agent.generate_report(
        quality_report=quality_pass,
        classification_report=classification_success,
        explanation_report=explanation_success,
    )
    json_str = default_report_agent.render_json(report)
    parsed = json.loads(json_str)
    assert parsed["report_id"] == report.report_id
    assert parsed["overall_status"] == ScreeningStatus.SCREENING_COMPLETED.value
    assert parsed["classification_result"]["predicted_grade"] == 2


# =========================================================================
# Scenario 16: Valid Markdown generation
# =========================================================================
def test_16_valid_markdown_generation(
    default_report_agent: ScreeningReportAgent,
    quality_pass: QualityReport,
    classification_success: ClassificationReport,
    explanation_success: ExplanationReport,
):
    report = default_report_agent.generate_report(
        quality_report=quality_pass,
        classification_report=classification_success,
        explanation_report=explanation_success,
    )
    md_str = default_report_agent.render_markdown(report)
    assert "# RetinaAI - Retinal Screening Report" in md_str
    assert "## 1. Executive Screening Outcome" in md_str
    assert "## 2. Image Quality Assessment" in md_str
    assert "## 3. Diabetic Retinopathy Classification" in md_str
    assert "## 4. Visual Explainability (Attention Rollout)" in md_str
    assert "## 5. Traceability & System Warnings" in md_str
    assert "## 6. Limitations & Regulatory Disclaimer" in md_str


# =========================================================================
# Scenario 17: Output files exist and are readable
# =========================================================================
def test_17_output_files_exist_and_readable(
    default_report_agent: ScreeningReportAgent,
    quality_pass: QualityReport,
    classification_success: ClassificationReport,
    explanation_success: ExplanationReport,
):
    report = default_report_agent.generate_report(
        quality_report=quality_pass,
        classification_report=classification_success,
        explanation_report=explanation_success,
        save_outputs=True,
    )
    assert report.json_path is not None
    assert report.markdown_path is not None
    assert Path(report.json_path).is_file()
    assert Path(report.markdown_path).is_file()

    # Read back files
    with open(report.json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        assert data["report_id"] == report.report_id

    with open(report.markdown_path, "r", encoding="utf-8") as f:
        content = f.read()
        assert report.report_id in content


# =========================================================================
# Scenario 18: Unique report filenames are generated
# =========================================================================
def test_18_unique_report_filenames(
    default_report_agent: ScreeningReportAgent,
    quality_pass: QualityReport,
    classification_success: ClassificationReport,
):
    report1 = default_report_agent.generate_report(
        quality_report=quality_pass,
        classification_report=classification_success,
        save_outputs=True,
    )
    report2 = default_report_agent.generate_report(
        quality_report=quality_pass,
        classification_report=classification_success,
        save_outputs=True,
    )
    assert report1.report_id != report2.report_id
    assert report1.json_path != report2.json_path
    assert report1.markdown_path != report2.markdown_path


# =========================================================================
# Scenario 19: Existing reports are not overwritten
# =========================================================================
def test_19_existing_reports_not_overwritten(
    default_report_agent: ScreeningReportAgent,
    quality_pass: QualityReport,
    classification_success: ClassificationReport,
):
    report1 = default_report_agent.generate_report(
        quality_report=quality_pass,
        classification_report=classification_success,
        save_outputs=True,
    )
    orig_json_path = Path(report1.json_path)
    orig_mtime = orig_json_path.stat().st_mtime

    # Generate second report
    report2 = default_report_agent.generate_report(
        quality_report=quality_pass,
        classification_report=classification_success,
        save_outputs=True,
    )
    assert orig_json_path.exists()
    assert orig_json_path.stat().st_mtime == orig_mtime
    assert Path(report2.json_path).exists()


# =========================================================================
# Scenario 20: Output directory creation works
# =========================================================================
def test_20_output_directory_creation(
    tmp_path: Path,
    quality_pass: QualityReport,
    classification_success: ClassificationReport,
):
    new_dir = tmp_path / "deep" / "nested" / "reports"
    agent = ScreeningReportAgent(output_dir=new_dir)
    report = agent.generate_report(
        quality_report=quality_pass,
        classification_report=classification_success,
        save_outputs=True,
    )
    assert (new_dir / "json").is_dir()
    assert (new_dir / "markdown").is_dir()
    assert Path(report.json_path).is_file()


# =========================================================================
# Scenario 21: File-writing errors are handled safely
# =========================================================================
def test_21_file_writing_errors_handled_safely(
    default_report_agent: ScreeningReportAgent,
    quality_pass: QualityReport,
    classification_success: ClassificationReport,
):
    with patch.object(default_report_agent, "save_report", side_effect=OSError("Disk write permission denied")):
        report = default_report_agent.generate_report(
            quality_report=quality_pass,
            classification_report=classification_success,
            save_outputs=True,
        )
        assert report is not None
        assert report.json_path is None
        assert report.markdown_path is None
        assert "Disk write permission denied" in report.error_message


# =========================================================================
# Scenario 22: Report warnings accurately reflect upstream warnings
# =========================================================================
def test_22_report_warnings_accurately_reflect_upstream_warnings(
    default_report_agent: ScreeningReportAgent,
    classification_success: ClassificationReport,
):
    qr_with_warn = QualityReport(
        image_id="patient_001",
        blur_variance=75.0,
        blur_status="BORDERLINE_BLUR",
        mean_retinal_intensity=80.0,
        exposure_status="NORMAL_EXPOSURE",
        overall_status="BORDERLINE",
        continue_automated_grading=True,
        quality_warnings=["Edge artifact detected", "Perimeter glare warning"],
    )
    report = default_report_agent.generate_report(
        quality_report=qr_with_warn,
        classification_report=classification_success,
        save_outputs=False,
    )
    assert "Edge artifact detected" in report.warnings
    assert "Perimeter glare warning" in report.warnings


# =========================================================================
# Scenario 23: No clinical referral or treatment recommendation is invented
# =========================================================================
def test_23_no_clinical_referral_or_treatment_invented(
    default_report_agent: ScreeningReportAgent,
    quality_pass: QualityReport,
    classification_success: ClassificationReport,
    explanation_success: ExplanationReport,
):
    report = default_report_agent.generate_report(
        quality_report=quality_pass,
        classification_report=classification_success,
        explanation_report=explanation_success,
    )
    md = default_report_agent.render_markdown(report).lower()

    # Prohibited non-scope prescriptive medical terms
    prohibited_terms = [
        "refer to ophthalmologist within",
        "urgent referral",
        "routine follow-up in",
        "laser photocoagulation recommended",
        "anti-vegf injection",
        "prescribe",
        "treatment regimen",
    ]
    for term in prohibited_terms:
        assert term not in md, f"Prohibited clinical recommendation found: {term}"


# =========================================================================
# Scenario 24: Explanation artifact paths are preserved correctly
# =========================================================================
def test_24_explanation_artifact_paths_preserved(
    default_report_agent: ScreeningReportAgent,
    quality_pass: QualityReport,
    classification_success: ClassificationReport,
    explanation_success: ExplanationReport,
):
    report = default_report_agent.generate_report(
        quality_report=quality_pass,
        classification_report=classification_success,
        explanation_report=explanation_success,
        save_outputs=False,
    )
    xr = report.explainability_result
    assert xr.attention_map_path == "outputs/agentic/explanations/individual/patient_001/attention_map.png"
    assert xr.heatmap_path == "outputs/agentic/explanations/individual/patient_001/heatmap.png"
    assert xr.overlay_path == "outputs/agentic/explanations/individual/patient_001/overlay.png"


# =========================================================================
# Scenario 25: Original upstream reports remain unchanged after report generation
# =========================================================================
def test_25_upstream_reports_remain_unchanged(
    default_report_agent: ScreeningReportAgent,
    quality_pass: QualityReport,
    classification_success: ClassificationReport,
    explanation_success: ExplanationReport,
):
    orig_q_dict = quality_pass.to_dict()
    orig_c_dict = classification_success.to_dict()
    orig_x_dict = explanation_success.to_dict()

    _ = default_report_agent.generate_report(
        quality_report=quality_pass,
        classification_report=classification_success,
        explanation_report=explanation_success,
        save_outputs=True,
    )

    # Verify no mutation
    assert quality_pass.to_dict() == orig_q_dict
    assert classification_success.to_dict() == orig_c_dict
    assert explanation_success.to_dict() == orig_x_dict
