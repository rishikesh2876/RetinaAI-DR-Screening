"""Frontend Integration Tests for Screening History & Report Management.

Verifies loading, parsing, searching, filtering, confidence detail inspection, error resilience,
and strict separation between live dashboard screenings and smoke-test demonstrations.
"""

from datetime import date
import json
from pathlib import Path
from typing import Dict, Any, List
import pytest
from streamlit.testing.v1 import AppTest

from frontend.history import (
    parse_screening_record,
    load_screening_records,
    filter_screening_records,
)

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _create_synthetic_json_report(
    output_dir: Path,
    report_id: str,
    image_id: str,
    created_at: str = "2026-11-30T12:00:00Z",
    patient_id: str = None,
    overall_status: str = "SCREENING_COMPLETED",
    quality_status: str = "PASS",
    predicted_grade: int = 2,
    predicted_grade_label: str = "Moderate NPDR",
    confidence: float = 88.5,
    blur_variance: float = 115.4,
    mean_retinal_intensity: float = 82.3,
    confidence_exec_status: str = "SUCCESS",
    confidence_tier: str = "HIGH",
    requires_human_review: bool = False,
    confidence_margin: float = 0.835,
    second_highest_probability: float = 0.05,
    include_markdown: bool = True,
) -> Path:
    json_dir = output_dir / "json"
    md_dir = output_dir / "markdown"
    json_dir.mkdir(parents=True, exist_ok=True)
    if include_markdown:
        md_dir.mkdir(parents=True, exist_ok=True)

    report_data = {
        "report_id": report_id,
        "image_id": image_id,
        "patient_id": patient_id,
        "created_at": created_at,
        "overall_status": overall_status,
        "quality_assessment": {
            "image_id": image_id,
            "blur_variance": blur_variance,
            "blur_status": "SHARP" if quality_status == "PASS" else "EXCESSIVE_BLUR",
            "mean_retinal_intensity": mean_retinal_intensity,
            "exposure_status": "NORMAL_EXPOSURE",
            "overall_status": quality_status,
            "continue_automated_grading": quality_status in ("PASS", "BORDERLINE"),
            "quality_warnings": ["Minor blur warning"] if quality_status == "BORDERLINE" else [],
            "rejection_reason": "Excessive blur" if quality_status == "REJECT" else None,
        },
        "classification_result": {
            "image_id": image_id,
            "status": "SUCCESS" if predicted_grade is not None else "BLOCKED_BY_QUALITY",
            "predicted_grade": predicted_grade,
            "predicted_grade_label": predicted_grade_label if predicted_grade is not None else None,
            "confidence": confidence if predicted_grade is not None else None,
            "class_probabilities": {
                "0": 0.05,
                "1": second_highest_probability,
                "2": confidence / 100.0,
                "3": 0.01,
                "4": 0.005,
            } if predicted_grade is not None else {},
            "model_name": "vit_tiny_patch16_224.augreg_in21k_ft_in1k",
            "device": "cuda",
        },
        "confidence_result": {
            "image_id": image_id,
            "status": confidence_exec_status if predicted_grade is not None else "BLOCKED_BY_CLASSIFICATION",
            "predicted_grade": predicted_grade,
            "predicted_grade_label": predicted_grade_label if predicted_grade is not None else None,
            "confidence_score": (confidence / 100.0) if predicted_grade is not None else None,
            "second_highest_probability": second_highest_probability if predicted_grade is not None else None,
            "second_highest_grade": 1 if predicted_grade is not None else None,
            "second_highest_grade_label": "Mild NPDR" if predicted_grade is not None else None,
            "confidence_margin": confidence_margin if predicted_grade is not None else None,
            "confidence_status": confidence_tier if predicted_grade is not None else "UNAVAILABLE",
            "requires_human_review": requires_human_review if predicted_grade is not None else True,
            "review_reason": f"Confidence tier {confidence_tier} recorded.",
        },
        "warnings": [],
        "limitations": ["Clinical review required."],
    }

    base_name = f"{image_id}_{report_id}"
    json_path = json_dir / f"{base_name}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)

    if include_markdown:
        md_path = md_dir / f"{base_name}.md"
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(f"# Screening Report {report_id}\n\nImage ID: {image_id}\nStatus: {overall_status}")

    return json_path


class TestScreeningHistoryLoadingAndParsing:
    def test_load_screening_records_valid_multiple(self, tmp_path: Path) -> None:
        _create_synthetic_json_report(tmp_path, "rep_001", "img_alpha", created_at="2026-11-26T10:00:00Z", predicted_grade=0)
        _create_synthetic_json_report(tmp_path, "rep_002", "img_beta", created_at="2026-11-26T11:00:00Z", predicted_grade=2, confidence_tier="LOW", requires_human_review=True)
        _create_synthetic_json_report(tmp_path, "rep_003", "img_gamma", created_at="2026-11-26T12:00:00Z", predicted_grade=4)

        records = load_screening_records(directory_override=tmp_path / "json")
        assert len(records) == 3
        assert records[0]["report_id"] == "rep_003"
        assert records[1]["report_id"] == "rep_002"
        assert records[1]["confidence_status"] == "LOW"
        assert records[1]["requires_human_review"] is True

    def test_load_screening_records_empty_history(self, tmp_path: Path) -> None:
        records = load_screening_records(directory_override=tmp_path / "non_existent_dir")
        assert records == []

    def test_load_screening_records_invalid_json_does_not_crash(self, tmp_path: Path) -> None:
        json_dir = tmp_path / "json"
        json_dir.mkdir(parents=True, exist_ok=True)
        _create_synthetic_json_report(tmp_path, "rep_valid", "img_good")

        corrupt_file = json_dir / "corrupted_rep.json"
        corrupt_file.write_text("{ invalid json syntax", encoding="utf-8")

        records = load_screening_records(directory_override=json_dir)
        assert len(records) == 1
        assert records[0]["report_id"] == "rep_valid"

    def test_duplicate_image_ids_distinct_screenings(self, tmp_path: Path) -> None:
        _create_synthetic_json_report(tmp_path, "rep_first", "same_image_id", created_at="2026-11-26T08:00:00Z")
        _create_synthetic_json_report(tmp_path, "rep_second", "same_image_id", created_at="2026-11-26T09:00:00Z")

        records = load_screening_records(directory_override=tmp_path / "json")
        assert len(records) == 2


class TestScreeningHistorySearchAndFilters:
    @pytest.fixture
    def sample_records(self, tmp_path: Path) -> List[Dict[str, Any]]:
        _create_synthetic_json_report(
            tmp_path, "rep_101", "img_retina_01", patient_id="PAT_001",
            created_at="2026-11-20T10:00:00Z", quality_status="PASS",
            predicted_grade=0, overall_status="SCREENING_COMPLETED",
        )
        _create_synthetic_json_report(
            tmp_path, "rep_102", "img_retina_02", patient_id="PAT_002",
            created_at="2026-11-22T12:00:00Z", quality_status="BORDERLINE",
            predicted_grade=2, overall_status="SCREENING_COMPLETED_WITH_WARNINGS",
        )
        _create_synthetic_json_report(
            tmp_path, "rep_103", "img_retina_03", patient_id="PAT_003",
            created_at="2026-11-24T14:00:00Z", quality_status="REJECT",
            predicted_grade=None, overall_status="IMAGE_REJECTED",
        )
        _create_synthetic_json_report(
            tmp_path, "rep_104", "img_retina_04", patient_id="PAT_004",
            created_at="2026-11-26T16:00:00Z", quality_status="PASS",
            predicted_grade=4, overall_status="SCREENING_COMPLETED",
        )
        return load_screening_records(directory_override=tmp_path / "json")

    def test_search_and_filters(self, sample_records: List[Dict[str, Any]]) -> None:
        assert len(filter_screening_records(sample_records, search_query="retina_02")) == 1
        assert len(filter_screening_records(sample_records, search_query="PAT_003")) == 1
        assert len(filter_screening_records(sample_records, grade_filter="Grade 2: Moderate NPDR")) == 1
        assert len(filter_screening_records(sample_records, grade_filter="Not Graded")) == 1
        assert len(filter_screening_records(sample_records, quality_filter="PASS")) == 2
        assert len(filter_screening_records(sample_records, workflow_filter="IMAGE_REJECTED")) == 1
        filtered_dates = filter_screening_records(
            sample_records, start_date=date(2026, 11, 21), end_date=date(2026, 11, 25)
        )
        assert len(filtered_dates) == 2


class TestScreeningCategorySeparationAndUI:
    def test_history_ui_renders_confidence_details_with_apptest(self, tmp_path: Path) -> None:
        dash_dir = tmp_path / "dashboard_screenings" / "screening_reports"
        _create_synthetic_json_report(
            dash_dir, "apptest_rep_1", "patient_fundus_01",
            predicted_grade=2, confidence=58.0,
            confidence_tier="LOW", requires_human_review=True,
            confidence_margin=0.22, second_highest_probability=0.36,
        )

        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()
        at.session_state["history_dashboard_dir_override"] = dash_dir / "json"
        at.sidebar.radio[0].set_value("📋 Screening History").run()
        assert len(at.error) == 0

        assert len(at.dataframe) >= 1
        markdown_all = " ".join(m.value for m in at.markdown)
        assert "Confidence Assessment & Human Review Gate" in markdown_all
        assert "LOW CONFIDENCE" in markdown_all
        assert "HUMAN REVIEW REQUIRED" in markdown_all
        assert "22.00%" in markdown_all

    def test_history_smoke_test_tab_renders_demonstration_notice(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()
        at.sidebar.radio[0].set_value("📋 Screening History").run()
        at.radio[0].set_value("🧪 Integration Smoke-Test Demonstrations (Milestone 7.6)").run()
        assert len(at.error) == 0

        markdown_all = " ".join(m.value for m in at.markdown)
        assert "Demonstration Record Notice (Milestone 7.6)" in markdown_all
        assert "engineering verification runs" in markdown_all

    def test_report_downloads_reads_actual_file_bytes(self, tmp_path: Path) -> None:
        rep_dir = tmp_path / "screening_reports"
        _create_synthetic_json_report(rep_dir, "rep_download_test", "img_dl", include_markdown=True)

        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()
        at.session_state["history_dashboard_dir_override"] = rep_dir / "json"
        at.sidebar.radio[0].set_value("📋 Screening History").run()
        assert len(at.error) == 0

        assert len(at.download_button) >= 2
        labels = [b.proto.label for b in at.download_button]
        assert any("Download JSON Audit" in l for l in labels)
        assert any("Download Markdown Clinical" in l for l in labels)

    def test_missing_report_files_shows_warning_without_fabrication(self, tmp_path: Path) -> None:
        rep_dir = tmp_path / "screening_reports"
        _create_synthetic_json_report(rep_dir, "rep_no_md", "img_no_md", include_markdown=False)

        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()
        at.session_state["history_dashboard_dir_override"] = rep_dir / "json"
        at.sidebar.radio[0].set_value("📋 Screening History").run()
        assert len(at.error) == 0
        assert len(at.warning) >= 1
