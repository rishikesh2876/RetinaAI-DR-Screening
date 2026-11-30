"""Screening Report Agent for RetinaAI Screening Pipeline.

This agent is responsible for:
1. Consolidating structured outputs from:
   - ImageQualityAgent (QualityReport)
   - DRClassificationAgent (ClassificationReport)
   - ConfidenceAgent (ConfidenceReport)
2. Enforcing cross-agent consistency and validation rules.
3. Determining the overall workflow screening status without modifying upstream predictions.
4. Generating human-readable Markdown and machine-readable JSON reports.
5. Managing persistent report artifacts under `outputs/screening_reports/`.

Strict scope boundaries:
- Does NOT perform image processing, DR classification, or confidence computation.
- Does NOT provide an independent clinical medical diagnosis.
- Does NOT invent referral recommendations, treatment regimens, or urgency intervals.
- Does NOT equate softmax probability to clinical certainty.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple, Union
import uuid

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
from src.utils.logger import get_logger

logger = get_logger("ScreeningReportAgent")

DEFAULT_LIMITATIONS: List[str] = [
    "RetinaAI is an automated AI-assisted research and screening pipeline and does NOT provide a definitive clinical medical diagnosis or treatment plan.",
    "Model confidence values and top-two probability margins represent uncalibrated softmax outputs of the neural network and do NOT signify clinical certainty or guarantee prediction correctness.",
    "Confidence tiers (HIGH, MODERATE, LOW) use provisional validation-derived thresholds and do NOT detect all model errors or substitute for clinical oversight.",
    "Screening outcomes must be reviewed and verified by a licensed ophthalmologist, optometrist, or qualified eye care specialist.",
]


class ScreeningReportAgent:
    """Specialist agent that consolidates multi-agent screening outputs into structured reports.

    Attributes:
        output_dir: Base directory for saving screening reports and metadata.
        project_name: Full project identifier.
        model_name: Neural network architecture descriptor.
        checkpoint_path: Path to the model weights checkpoint.
        limitations: Standard list of non-clinical regulatory disclaimers.
    """

    def __init__(
        self,
        output_dir: Union[str, Path] = "outputs/screening_reports",
        project_name: str = "RetinaAI - Agentic AI-Assisted Diabetic Retinopathy Screening",
        model_name: str = "vit_tiny_patch16_224.augreg_in21k_ft_in1k",
        checkpoint_path: str = "checkpoints/vit/original/best_model.pth",
        limitations: Optional[List[str]] = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.project_name = project_name
        self.model_name = model_name
        self.checkpoint_path = str(checkpoint_path)
        self.limitations = limitations if limitations is not None else list(DEFAULT_LIMITATIONS)

    def generate_report(
        self,
        quality_report: Optional[QualityReport],
        classification_report: Optional[ClassificationReport],
        confidence_report: Optional[ConfidenceReport] = None,
        image_id: Optional[str] = None,
        save_outputs: bool = True,
    ) -> ScreeningReport:
        """Consolidates upstream agent reports into a standardized ScreeningReport.

        Args:
            quality_report: Structured output from ImageQualityAgent.
            classification_report: Structured output from DRClassificationAgent.
            confidence_report: Optional output from ConfidenceAgent.
            image_id: Optional image identifier. Inferred from reports if not provided.
            save_outputs: Whether to write JSON and Markdown reports to disk.

        Returns:
            Fully populated ScreeningReport dataclass.
        """
        created_at = datetime.now(timezone.utc).isoformat()
        report_id = f"rep_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"

        # -----------------------------------------------------------------
        # 1. Resolve and Validate Image Identifiers
        # -----------------------------------------------------------------
        candidate_ids = []
        if image_id is not None and str(image_id).strip():
            candidate_ids.append(str(image_id).strip())
        if quality_report is not None and getattr(quality_report, "image_id", None):
            candidate_ids.append(str(quality_report.image_id).strip())
        if classification_report is not None and getattr(classification_report, "image_id", None):
            candidate_ids.append(str(classification_report.image_id).strip())
        if confidence_report is not None and getattr(confidence_report, "image_id", None):
            candidate_ids.append(str(confidence_report.image_id).strip())

        unique_ids = list(dict.fromkeys(candidate_ids))
        resolved_image_id = unique_ids[0] if unique_ids else "unknown_image"

        warnings: List[str] = []
        error_message: Optional[str] = None

        # Check for image ID mismatch across agents
        if len(unique_ids) > 1:
            mismatch_msg = f"Cross-agent image ID mismatch detected: {unique_ids}"
            logger.warning(mismatch_msg)
            warnings.append(mismatch_msg)
            overall_status = ScreeningStatus.SCREENING_FAILED.value
            error_message = f"Validation error: {mismatch_msg}"
            return self._build_and_save_report(
                report_id=report_id,
                image_id=resolved_image_id,
                created_at=created_at,
                overall_status=overall_status,
                quality_assessment=quality_report,
                classification_result=classification_report,
                confidence_result=confidence_report,
                warnings=warnings,
                error_message=error_message,
                save_outputs=save_outputs,
            )

        # -----------------------------------------------------------------
        # 2. Check for Missing Quality Report
        # -----------------------------------------------------------------
        if quality_report is None:
            err = "Quality assessment report is missing. Automated screening cannot proceed."
            logger.error(err)
            return self._build_and_save_report(
                report_id=report_id,
                image_id=resolved_image_id,
                created_at=created_at,
                overall_status=ScreeningStatus.SCREENING_FAILED.value,
                quality_assessment=None,
                classification_result=classification_report,
                confidence_result=confidence_report,
                warnings=warnings,
                error_message=err,
                save_outputs=save_outputs,
            )

        # Aggregate upstream warnings
        if quality_report.quality_warnings:
            for w in quality_report.quality_warnings:
                if w not in warnings:
                    warnings.append(w)

        if classification_report is not None and classification_report.quality_warnings:
            for w in classification_report.quality_warnings:
                if w not in warnings:
                    warnings.append(w)

        # -----------------------------------------------------------------
        # 3. Determine Overall Screening Status
        # -----------------------------------------------------------------
        q_status = quality_report.overall_status
        can_grade = quality_report.continue_automated_grading

        # Case A: Quality Rejected or Invalid Input
        if not can_grade or q_status in (OverallQualityStatus.REJECT.value, OverallQualityStatus.INVALID_INPUT.value):
            if classification_report is not None and classification_report.status == ClassificationStatus.SUCCESS.value:
                inconsistent_msg = (
                    f"Inconsistent pipeline state: Image quality rejected (status='{q_status}'), "
                    f"but classification reported SUCCESS."
                )
                logger.error(inconsistent_msg)
                warnings.append(inconsistent_msg)
                overall_status = ScreeningStatus.SCREENING_FAILED.value
                error_message = f"Cross-agent validation failure: {inconsistent_msg}"
            else:
                overall_status = ScreeningStatus.IMAGE_REJECTED.value
                error_message = quality_report.rejection_reason or "Image quality rejected; automated grading blocked."

        # Case B: Quality Permitted Grading (PASS or BORDERLINE)
        else:
            if classification_report is None:
                overall_status = ScreeningStatus.CLASSIFICATION_FAILED.value
                error_message = "DR classification report is missing."
            elif classification_report.status == ClassificationStatus.BLOCKED_BY_QUALITY.value:
                inconsistent_msg = "Inconsistent state: Quality permitted grading but classification reported BLOCKED_BY_QUALITY."
                logger.error(inconsistent_msg)
                warnings.append(inconsistent_msg)
                overall_status = ScreeningStatus.SCREENING_FAILED.value
                error_message = inconsistent_msg
            elif classification_report.status == ClassificationStatus.FAILED_CLASSIFICATION.value:
                overall_status = ScreeningStatus.CLASSIFICATION_FAILED.value
                error_message = classification_report.error_message or "DR classification failed during model inference."
            elif classification_report.status == ClassificationStatus.SUCCESS.value:
                # Classification succeeded; evaluate ConfidenceReport
                if confidence_report is None:
                    overall_status = ScreeningStatus.CLASSIFICATION_COMPLETED_CONFIDENCE_UNAVAILABLE.value
                    warnings.append("Confidence assessment report was not provided or is unavailable; human review advised.")
                elif confidence_report.status == ConfidenceExecutionStatus.SUCCESS.value:
                    c_tier = confidence_report.confidence_status
                    if c_tier == ConfidenceStatus.LOW.value or confidence_report.requires_human_review:
                        warnings.append(
                            f"Human review flagged ({c_tier} confidence): "
                            f"{confidence_report.review_reason or 'Low confidence or narrow top-two margin.'}"
                        )
                    elif c_tier == ConfidenceStatus.MODERATE.value:
                        warnings.append(
                            f"Moderate confidence uncertainty: "
                            f"{confidence_report.review_reason or 'Interpret prediction cautiously.'}"
                        )

                    if q_status == OverallQualityStatus.BORDERLINE.value or len(warnings) > 0:
                        overall_status = ScreeningStatus.SCREENING_COMPLETED_WITH_WARNINGS.value
                    else:
                        overall_status = ScreeningStatus.SCREENING_COMPLETED.value
                elif confidence_report.status in (
                    ConfidenceExecutionStatus.FAILED_CONFIDENCE.value,
                    ConfidenceExecutionStatus.BLOCKED_BY_CLASSIFICATION.value,
                ):
                    overall_status = ScreeningStatus.CLASSIFICATION_COMPLETED_CONFIDENCE_UNAVAILABLE.value
                    conf_err = confidence_report.error_message or confidence_report.status
                    warnings.append(f"Confidence assessment unavailable ({conf_err}); human review required.")
                else:
                    overall_status = ScreeningStatus.CLASSIFICATION_COMPLETED_CONFIDENCE_UNAVAILABLE.value
                    warnings.append(f"Confidence assessment status: {confidence_report.status}")
            else:
                overall_status = ScreeningStatus.SCREENING_FAILED.value
                error_message = f"Unrecognized classification status: '{classification_report.status}'"

        # -----------------------------------------------------------------
        # 4. Construct and Save Final Report
        # -----------------------------------------------------------------
        return self._build_and_save_report(
            report_id=report_id,
            image_id=resolved_image_id,
            created_at=created_at,
            overall_status=overall_status,
            quality_assessment=quality_report,
            classification_result=classification_report,
            confidence_result=confidence_report,
            warnings=warnings,
            error_message=error_message,
            save_outputs=save_outputs,
        )

    def _build_and_save_report(
        self,
        report_id: str,
        image_id: str,
        created_at: str,
        overall_status: str,
        quality_assessment: Optional[QualityReport],
        classification_result: Optional[ClassificationReport],
        confidence_result: Optional[ConfidenceReport],
        warnings: List[str],
        error_message: Optional[str],
        save_outputs: bool,
    ) -> ScreeningReport:
        """Assembles dataclass and optionally writes serialized files to disk."""
        report = ScreeningReport(
            report_id=report_id,
            image_id=image_id,
            created_at=created_at,
            overall_status=overall_status,
            quality_assessment=quality_assessment,
            classification_result=classification_result,
            confidence_result=confidence_result,
            warnings=warnings,
            limitations=list(self.limitations),
            json_path=None,
            markdown_path=None,
            error_message=error_message,
        )

        if save_outputs:
            try:
                json_path, md_path = self.save_report(report)
                report.json_path = json_path
                report.markdown_path = md_path
            except Exception as e:
                logger.error(f"Failed to persist screening report {report_id}: {e}")
                if report.error_message:
                    report.error_message += f" | File persistence error: {e}"
                else:
                    report.error_message = f"File persistence error: {e}"

        return report

    def render_markdown(self, report: ScreeningReport) -> str:
        """Renders the screening report into clean, professional GitHub-flavored Markdown."""
        lines = []
        lines.append("# RetinaAI - Retinal Screening Report")
        lines.append("")
        lines.append(f"> **System:** {self.project_name}  ")
        lines.append(f"> **Model Architecture:** `{self.model_name}`  ")
        lines.append(f"> **Checkpoint:** `{self.checkpoint_path}`  ")
        lines.append(f"> **Generated:** `{report.created_at}`")
        lines.append("")

        # Section 1: Identification & Workflow Outcome
        lines.append("## 1. Executive Screening Outcome")
        lines.append("")
        lines.append(f"- **Report ID:** `{report.report_id}`")
        lines.append(f"- **Image ID:** `{report.image_id}`")
        lines.append(f"- **Overall Workflow Status:** `{report.overall_status}`")
        if report.confidence_result is not None:
            lines.append(f"- **Confidence Status:** `{report.confidence_result.confidence_status}`")
            lines.append(f"- **Human Review Required:** `{'YES' if report.confidence_result.requires_human_review else 'NO'}`")
        if report.error_message:
            lines.append(f"- **Status Detail / Message:** {report.error_message}")
        lines.append("")

        # Section 2: Image Quality Assessment
        lines.append("## 2. Image Quality Assessment")
        lines.append("")
        qr = report.quality_assessment
        if qr is None:
            lines.append("*Quality assessment report is unavailable.*")
        else:
            lines.append(f"- **Overall Quality Decision:** `{qr.overall_status}`")
            lines.append(f"- **Automated Grading Permitted:** `{'YES' if qr.continue_automated_grading else 'NO'}`")
            lines.append(f"- **Blur Variance (Laplacian):** `{qr.blur_variance:.2f}` (Assessment: `{qr.blur_status}`)" if qr.blur_variance is not None else f"- **Blur Status:** `{qr.blur_status}`")
            lines.append(f"- **Mean Retinal Intensity:** `{qr.mean_retinal_intensity:.2f}` (Assessment: `{qr.exposure_status}`)" if qr.mean_retinal_intensity is not None else f"- **Exposure Status:** `{qr.exposure_status}`")
            if qr.rejection_reason:
                lines.append(f"- **Rejection Reason:** {qr.rejection_reason}")
            if qr.quality_warnings:
                lines.append("- **Quality Warnings:**")
                for w in qr.quality_warnings:
                    lines.append(f"  - {w}")
        lines.append("")

        # Section 3: Diabetic Retinopathy Classification
        lines.append("## 3. Diabetic Retinopathy Classification")
        lines.append("")
        cr = report.classification_result
        if cr is None:
            lines.append("*DR classification was not executed or is unavailable.*")
        elif report.overall_status == ScreeningStatus.IMAGE_REJECTED.value:
            lines.append("> [!IMPORTANT]")
            lines.append("> Automated DR grading was **BLOCKED** due to inadequate image quality.")
            lines.append("> Any preliminary model output is invalidated and excluded from consideration.")
        elif cr.status != ClassificationStatus.SUCCESS.value:
            lines.append(f"- **Classification Status:** `{cr.status}`")
            lines.append(f"- **Error Detail:** {cr.error_message or 'Classification could not be completed.'}")
        else:
            lines.append(f"- **Classification Status:** `{cr.status}`")
            lines.append(f"- **Model-Predicted DR Grade:** `Grade {cr.predicted_grade}`")
            lines.append(f"- **Predicted Grade Label:** **{cr.predicted_grade_label}**")
            lines.append(f"- **Model Softmax Confidence:** **{cr.confidence:.2f}%**" if cr.confidence is not None else "- **Confidence:** `N/A`")
            lines.append(f"- **Inference Device:** `{cr.device}`")
            lines.append("")
            if cr.class_probabilities:
                lines.append("### Class Probability Distribution")
                lines.append("")
                lines.append("| Grade | Severity Description | Probability |")
                lines.append("| :---: | :--- | :---: |")
                for grade_key, prob in cr.class_probabilities.items():
                    pct = f"{prob * 100.0:.2f}%" if prob <= 1.0 else f"{prob:.2f}%"
                    lines.append(f"| {grade_key} | {self._format_class_desc(grade_key)} | {pct} |")
                lines.append("")
        lines.append("")

        # Section 4: Confidence Assessment
        lines.append("## 4. Confidence Assessment & Uncertainty Analysis")
        lines.append("")
        cf = report.confidence_result
        if cf is None:
            lines.append("*Confidence assessment was not executed or is unavailable.*")
        elif cf.status == ConfidenceExecutionStatus.SUCCESS.value:
            lines.append(f"- **Execution Status:** `{cf.status}`")
            lines.append(f"- **Confidence Status:** **`{cf.confidence_status}`**")
            lines.append(f"- **Maximum Softmax Probability:** **{cf.confidence_score * 100.0:.2f}%**" if cf.confidence_score is not None else "- **Maximum Softmax Probability:** `N/A`")
            if cf.second_highest_probability is not None:
                runner_up_desc = (
                    f"Grade {cf.second_highest_grade} ({cf.second_highest_grade_label})"
                    if cf.second_highest_grade is not None
                    else "Runner-Up Class"
                )
                lines.append(f"- **Second-Highest Probability:** `{cf.second_highest_probability * 100.0:.2f}%` ({runner_up_desc})")
            else:
                lines.append("- **Second-Highest Probability:** `N/A`")
            lines.append(f"- **Top-Two Probability Margin:** **{cf.confidence_margin * 100.0:.2f}%**" if cf.confidence_margin is not None else "- **Top-Two Probability Margin:** `N/A`")
            lines.append(f"- **Human Review Flag (`requires_human_review`):** **`{'YES' if cf.requires_human_review else 'NO'}`**")
            if cf.review_reason:
                lines.append(f"- **Review / Assessment Rationale:** {cf.review_reason}")
            lines.append("")
            lines.append("> [!NOTE]")
            lines.append("> Softmax confidence and top-two probability margins are uncalibrated neural network outputs.")
            lines.append("> They do not guarantee prediction correctness, detect all errors, or constitute calibrated clinical risk.")
        else:
            lines.append(f"- **Execution Status:** `{cf.status}`")
            lines.append(f"- **Confidence Status:** `{cf.confidence_status}`")
            lines.append(f"- **Human Review Flag:** `{'YES' if cf.requires_human_review else 'NO'}`")
            lines.append(f"- **Notice:** Confidence assessment could not be completed ({cf.error_message or 'Upstream condition'}).")
            if cf.review_reason:
                lines.append(f"- **Review Rationale:** {cf.review_reason}")
            if report.classification_result and report.classification_result.status == ClassificationStatus.SUCCESS.value:
                lines.append("- **Traceability Note:** Upstream DR classification remains intact and preserved; human review is flagged.")
        lines.append("")

        # Section 5: Warnings and Notifications
        lines.append("## 5. Traceability & System Warnings")
        lines.append("")
        if report.warnings:
            for w in report.warnings:
                lines.append(f"- ⚠️ {w}")
        else:
            lines.append("No system warnings were flagged during this screening session.")
        lines.append("")

        # Section 6: Limitations & Non-Clinical Disclaimer
        lines.append("## 6. Limitations & Regulatory Disclaimer")
        lines.append("")
        for lim in report.limitations:
            lines.append(f"- {lim}")
        lines.append("")
        lines.append("---")
        lines.append("*RetinaAI Multi-Agent Automated Screening Pipeline - End of Report*")
        return "\n".join(lines)

    def render_json(self, report: ScreeningReport) -> str:
        """Serializes the report into a formatted, strictly typed JSON string."""
        return json.dumps(report.to_dict(), indent=2)

    def save_report(self, report: ScreeningReport) -> Tuple[str, str]:
        """Saves JSON and Markdown report files to disk without overwriting existing files."""
        json_dir = self.output_dir / "json"
        md_dir = self.output_dir / "markdown"
        json_dir.mkdir(parents=True, exist_ok=True)
        md_dir.mkdir(parents=True, exist_ok=True)

        safe_img_id = "".join(c if c.isalnum() or c in "._-" else "_" for c in report.image_id)
        safe_rep_id = "".join(c if c.isalnum() or c in "._-" else "_" for c in report.report_id)

        base_filename = f"{safe_img_id}_{safe_rep_id}"
        json_path = json_dir / f"{base_filename}.json"
        md_path = md_dir / f"{base_filename}.md"

        counter = 1
        while json_path.exists() or md_path.exists():
            json_path = json_dir / f"{base_filename}_{counter}.json"
            md_path = md_dir / f"{base_filename}_{counter}.md"
            counter += 1

        with open(json_path, "w", encoding="utf-8") as f:
            f.write(self.render_json(report))

        with open(md_path, "w", encoding="utf-8") as f:
            f.write(self.render_markdown(report))

        self._update_metadata_ledger(report, str(json_path), str(md_path))

        logger.info(f"Screening report saved: JSON -> {json_path.name}, MD -> {md_path.name}")
        return str(json_path), str(md_path)

    def _update_metadata_ledger(self, report: ScreeningReport, json_path: str, md_path: str) -> None:
        """Updates the central report metadata tracking ledger."""
        ledger_path = self.output_dir / "report_metadata.json"
        ledger_data: Dict[str, Any] = {
            "agent": "ScreeningReportAgent",
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "reports": {},
        }
        if ledger_path.is_file():
            try:
                with open(ledger_path, "r", encoding="utf-8") as f:
                    ledger_data = json.load(f)
            except Exception:
                pass

        if "reports" not in ledger_data:
            ledger_data["reports"] = {}

        pred_grade = None
        conf = None
        if report.classification_result:
            pred_grade = report.classification_result.predicted_grade
            conf = report.classification_result.confidence

        conf_status = None
        req_review = None
        if report.confidence_result:
            conf_status = report.confidence_result.confidence_status
            req_review = report.confidence_result.requires_human_review

        ledger_data["reports"][report.report_id] = {
            "report_id": report.report_id,
            "image_id": report.image_id,
            "created_at": report.created_at,
            "overall_status": report.overall_status,
            "predicted_grade": pred_grade,
            "confidence": conf,
            "confidence_status": conf_status,
            "requires_human_review": req_review,
            "quality_status": report.quality_assessment.overall_status if report.quality_assessment else None,
            "warnings_count": len(report.warnings),
            "json_path": json_path,
            "markdown_path": md_path,
        }

        with open(ledger_path, "w", encoding="utf-8") as f:
            json.dump(ledger_data, f, indent=2)

    def _format_class_desc(self, key: str) -> str:
        """Helper to return consistent label description for table display."""
        mapping = {
            "0": "No Diabetic Retinopathy",
            "1": "Mild Non-Proliferative DR",
            "2": "Moderate Non-Proliferative DR",
            "3": "Severe Non-Proliferative DR",
            "4": "Proliferative Diabetic Retinopathy",
            "Grade 0": "No Diabetic Retinopathy",
            "Grade 1": "Mild Non-Proliferative DR",
            "Grade 2": "Moderate Non-Proliferative DR",
            "Grade 3": "Severe Non-Proliferative DR",
            "Grade 4": "Proliferative Diabetic Retinopathy",
        }
        if key in mapping:
            return mapping[key]
        prefix = key.split(" (")[0].strip() if " (" in key else key
        return mapping.get(prefix, key)
