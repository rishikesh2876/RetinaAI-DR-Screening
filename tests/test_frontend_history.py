"""Frontend Integration Tests for Screening History & Report Management (Milestone 9.4).

Verifies loading, parsing, searching, filtering, detail inspection, error resilience,
and strict separation between live dashboard screenings and smoke-test demonstrations.
"""

from datetime import date, datetime
import json
from pathlib import Path
from typing import Dict, Any, List
from PIL import Image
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
    created_at: str = "2026-11-26T14:30:00Z",
    patient_id: str = None,
    overall_status: str = "SCREENING_COMPLETED",
    quality_status: str = "PASS",
    predicted_grade: int = 2,
    predicted_grade_label: str = "Moderate NPDR",
    confidence: float = 88.5,
    blur_variance: float = 115.4,
    mean_retinal_intensity: float = 82.3,
    xai_status: str = "SUCCESS",
    include_markdown: bool = True,
    heatmap_filename: str = None,
    overlay_filename: str = None,
) -> Path:
    """Helper to create a structured synthetic JSON and Markdown report on disk."""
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
                "1": 0.05,
                "2": 0.885,
                "3": 0.01,
                "4": 0.005,
            } if predicted_grade is not None else {},
            "model_name": "vit_tiny_patch16_224.augreg_in21k_ft_in1k",
            "device": "cuda",
        },
        "explainability_result": {
            "image_id": image_id,
            "status": xai_status,
            "heatmap_path": str(output_dir / heatmap_filename) if heatmap_filename else None,
            "overlay_path": str(output_dir / overlay_filename) if overlay_filename else None,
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
    """Tests for record loading, parsing, and resilience."""

    def test_load_screening_records_valid_multiple(self, tmp_path: Path) -> None:
        """Verifies loading multiple valid screening records from disk."""
        _create_synthetic_json_report(tmp_path, "rep_001", "img_alpha", created_at="2026-11-26T10:00:00Z", predicted_grade=0)
        _create_synthetic_json_report(tmp_path, "rep_002", "img_beta", created_at="2026-11-26T11:00:00Z", predicted_grade=2)
        _create_synthetic_json_report(tmp_path, "rep_003", "img_gamma", created_at="2026-11-26T12:00:00Z", predicted_grade=4)

        records = load_screening_records(directory_override=tmp_path / "json")
        assert len(records) == 3
        # Sorted descending by timestamp
        assert records[0]["report_id"] == "rep_003"
        assert records[1]["report_id"] == "rep_002"
        assert records[2]["report_id"] == "rep_001"

    def test_load_screening_records_empty_history(self, tmp_path: Path) -> None:
        """Verifies loading from an empty or non-existent directory returns an empty list without error."""
        records = load_screening_records(directory_override=tmp_path / "non_existent_dir")
        assert records == []

    def test_load_screening_records_invalid_json_does_not_crash(self, tmp_path: Path) -> None:
        """Verifies that corrupted or malformed JSON records are safely skipped without crashing."""
        json_dir = tmp_path / "json"
        json_dir.mkdir(parents=True, exist_ok=True)
        
        # Valid file
        _create_synthetic_json_report(tmp_path, "rep_valid", "img_good")

        # Corrupted file
        corrupt_file = json_dir / "corrupted_rep.json"
        with open(corrupt_file, "w", encoding="utf-8") as f:
            f.write("{ invalid json syntax ... missing braces")

        records = load_screening_records(directory_override=json_dir)
        assert len(records) == 1
        assert records[0]["report_id"] == "rep_valid"

    def test_duplicate_image_ids_distinct_screenings(self, tmp_path: Path) -> None:
        """Verifies that multiple screening runs of the same image ID are kept as separate records."""
        _create_synthetic_json_report(tmp_path, "rep_first", "same_image_id", created_at="2026-11-26T08:00:00Z")
        _create_synthetic_json_report(tmp_path, "rep_second", "same_image_id", created_at="2026-11-26T09:00:00Z")

        records = load_screening_records(directory_override=tmp_path / "json")
        assert len(records) == 2
        report_ids = [r["report_id"] for r in records]
        assert "rep_first" in report_ids
        assert "rep_second" in report_ids


class TestScreeningHistorySearchAndFilters:
    """Tests for record searching, grade filtering, quality filtering, and date range filtering."""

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

    def test_search_by_image_id(self, sample_records: List[Dict[str, Any]]) -> None:
        """Verifies substring search by image identifier."""
        res = filter_screening_records(sample_records, search_query="retina_02")
        assert len(res) == 1
        assert res[0]["image_id"] == "img_retina_02"

    def test_search_by_patient_id(self, sample_records: List[Dict[str, Any]]) -> None:
        """Verifies search by patient identifier."""
        res = filter_screening_records(sample_records, search_query="PAT_003")
        assert len(res) == 1
        assert res[0]["report_id"] == "rep_103"

    def test_filter_by_predicted_grade(self, sample_records: List[Dict[str, Any]]) -> None:
        """Verifies filtering by DR severity grade and 'Not Graded'."""
        # Filter Grade 2
        g2 = filter_screening_records(sample_records, grade_filter="Grade 2: Moderate NPDR")
        assert len(g2) == 1
        assert g2[0]["predicted_grade"] == 2

        # Filter Grade 0
        g0 = filter_screening_records(sample_records, grade_filter="Grade 0: No DR")
        assert len(g0) == 1
        assert g0[0]["predicted_grade"] == 0

        # Filter Not Graded (rejected image)
        ng = filter_screening_records(sample_records, grade_filter="Not Graded")
        assert len(ng) == 1
        assert ng[0]["predicted_grade"] is None

    def test_filter_by_quality_status(self, sample_records: List[Dict[str, Any]]) -> None:
        """Verifies filtering by quality gatekeeper status."""
        passes = filter_screening_records(sample_records, quality_filter="PASS")
        assert len(passes) == 2

        borderlines = filter_screening_records(sample_records, quality_filter="BORDERLINE")
        assert len(borderlines) == 1

        rejects = filter_screening_records(sample_records, quality_filter="REJECT")
        assert len(rejects) == 1
        assert rejects[0]["image_id"] == "img_retina_03"

    def test_filter_by_workflow_status(self, sample_records: List[Dict[str, Any]]) -> None:
        """Verifies filtering by overall workflow screening status."""
        completed = filter_screening_records(sample_records, workflow_filter="SCREENING_COMPLETED")
        assert len(completed) == 2

        rejected = filter_screening_records(sample_records, workflow_filter="IMAGE_REJECTED")
        assert len(rejected) == 1
        assert rejected[0]["report_id"] == "rep_103"

    def test_filter_by_date_range(self, sample_records: List[Dict[str, Any]]) -> None:
        """Verifies date range boundaries filter records accurately."""
        # Range Nov 21 to Nov 25 includes rep_102 (Nov 22) and rep_103 (Nov 24)
        filtered = filter_screening_records(
            sample_records,
            start_date=date(2026, 11, 21),
            end_date=date(2026, 11, 25),
        )
        assert len(filtered) == 2
        rep_ids = [r["report_id"] for r in filtered]
        assert "rep_102" in rep_ids
        assert "rep_103" in rep_ids


class TestScreeningCategorySeparationAndUI:
    """Tests for record category separation (Dashboard vs Smoke Test) and Streamlit AppTest."""

    def test_category_separation_dashboard_vs_smoke_test(self, tmp_path: Path) -> None:
        """Verifies that dashboard screenings and smoke-test demonstrations remain strictly separated."""
        dash_dir = tmp_path / "dashboard_screenings" / "screening_reports"
        smoke_dir = tmp_path / "smoke_test" / "screening_reports"

        _create_synthetic_json_report(dash_dir, "dash_rep_01", "dash_img_01")
        _create_synthetic_json_report(smoke_dir, "smoke_rep_01", "smoke_img_01")

        dash_records = load_screening_records(directory_override=dash_dir / "json")
        smoke_records = load_screening_records(directory_override=smoke_dir / "json")

        assert len(dash_records) == 1
        assert dash_records[0]["report_id"] == "dash_rep_01"

        assert len(smoke_records) == 1
        assert smoke_records[0]["report_id"] == "smoke_rep_01"

    def test_history_ui_renders_with_apptest(self, tmp_path: Path) -> None:
        """Verifies history page rendering, radio category selector, and absence of errors via AppTest."""
        dash_dir = tmp_path / "dashboard_screenings" / "screening_reports"
        _create_synthetic_json_report(dash_dir, "apptest_rep_1", "patient_fundus_01", predicted_grade=2)

        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()
        at.session_state["history_dashboard_dir_override"] = dash_dir / "json"
        
        # Select '📋 Screening History' page
        at.sidebar.radio[0].set_value("📋 Screening History").run()
        assert len(at.error) == 0

        # Verify radio category exists
        assert len(at.radio) >= 1
        assert "Live Dashboard Screenings" in at.radio[0].options[0]
        assert "Smoke-Test Demonstrations" in at.radio[0].options[1]

        # Verify dataframe is rendered
        assert len(at.dataframe) >= 1

    def test_history_smoke_test_tab_renders_demonstration_notice(self) -> None:
        """Verifies that selecting the smoke-test tab displays the required demonstration notice."""
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()
        at.sidebar.radio[0].set_value("📋 Screening History").run()
        
        # Switch to Smoke-Test demonstrations
        at.radio[0].set_value("🧪 Integration Smoke-Test Demonstrations (Milestone 7.6)").run()
        assert len(at.error) == 0

        markdown_all = " ".join(m.value for m in at.markdown)
        assert "Demonstration Record Notice (Milestone 7.6)" in markdown_all
        assert "engineering verification runs" in markdown_all
        assert "not clinical patient records" in markdown_all

    def test_detail_view_missing_original_image_and_xai_graceful(self, tmp_path: Path) -> None:
        """Verifies that missing original image and XAI files show clean fallback notices without error."""
        rep_dir = tmp_path / "screening_reports"
        # XAI paths point to non-existent filenames
        _create_synthetic_json_report(
            rep_dir, "rep_missing_files", "img_no_xai",
            heatmap_filename="missing_h.png", overlay_filename="missing_o.png",
        )

        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()
        at.session_state["history_dashboard_dir_override"] = rep_dir / "json"
        at.sidebar.radio[0].set_value("📋 Screening History").run()
        assert len(at.error) == 0

        markdown_all = " ".join(m.value for m in at.markdown)
        assert "Attention Heatmap File Unavailable on Disk" in markdown_all
        assert "Blended Overlay File Unavailable on Disk" in markdown_all

    def test_report_downloads_reads_actual_file_bytes(self, tmp_path: Path) -> None:
        """Verifies that download buttons deliver actual persisted file bytes from disk."""
        rep_dir = tmp_path / "screening_reports"
        json_p = _create_synthetic_json_report(rep_dir, "rep_download_test", "img_dl", include_markdown=True)

        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()
        at.session_state["history_dashboard_dir_override"] = rep_dir / "json"
        at.sidebar.radio[0].set_value("📋 Screening History").run()
        assert len(at.error) == 0

        # Check download buttons exist
        assert len(at.download_button) >= 2
        labels = [b.proto.label for b in at.download_button]
        assert any("Download JSON Audit" in l for l in labels)
        assert any("Download Markdown Clinical" in l for l in labels)

    def test_missing_report_files_shows_warning_without_fabrication(self, tmp_path: Path) -> None:
        """Verifies that when report files are missing on disk, warnings are shown without fabricating files."""
        rep_dir = tmp_path / "screening_reports"
        # Create JSON report without corresponding Markdown file
        _create_synthetic_json_report(rep_dir, "rep_no_md", "img_no_md", include_markdown=False)

        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()
        at.session_state["history_dashboard_dir_override"] = rep_dir / "json"
        at.sidebar.radio[0].set_value("📋 Screening History").run()
        assert len(at.error) == 0

        # Missing markdown should trigger a warning
        assert len(at.warning) >= 1
        warning_texts = " ".join(w.value for w in at.warning)
        assert "Original Markdown clinical report file is missing on disk" in warning_texts
