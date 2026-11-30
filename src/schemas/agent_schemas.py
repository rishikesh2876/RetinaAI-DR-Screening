"""Agent Schemas for RetinaAI Multi-Agent System.

Provides strictly typed dataclasses for communication between agents.
Zero external dependency (standard library dataclasses and typing).
"""

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Optional, List, Dict, Any


class BlurStatus(str, Enum):
    """Status enumeration for image blur assessment."""
    SHARP = "SHARP"
    BORDERLINE_BLUR = "BORDERLINE_BLUR"
    EXCESSIVE_BLUR = "EXCESSIVE_BLUR"
    INVALID_INPUT = "INVALID_INPUT"


class ExposureStatus(str, Enum):
    """Status enumeration for image exposure assessment."""
    NORMAL_EXPOSURE = "NORMAL_EXPOSURE"
    BORDERLINE_UNDEREXPOSED = "BORDERLINE_UNDEREXPOSED"
    SEVERELY_UNDEREXPOSED = "SEVERELY_UNDEREXPOSED"
    BORDERLINE_OVEREXPOSED = "BORDERLINE_OVEREXPOSED"
    SEVERELY_OVEREXPOSED = "SEVERELY_OVEREXPOSED"
    INVALID_INPUT = "INVALID_INPUT"


class OverallQualityStatus(str, Enum):
    """Overall quality decision status."""
    PASS = "PASS"
    BORDERLINE = "BORDERLINE"
    REJECT = "REJECT"
    INVALID_INPUT = "INVALID_INPUT"


class ClassificationStatus(str, Enum):
    """Execution status for DR classification agent."""
    SUCCESS = "SUCCESS"
    BLOCKED_BY_QUALITY = "BLOCKED_BY_QUALITY"
    FAILED_CLASSIFICATION = "FAILED_CLASSIFICATION"


class ExplanationStatus(str, Enum):
    """Execution status for standalone Explainability research module."""
    SUCCESS = "SUCCESS"
    BLOCKED_BY_CLASSIFICATION = "BLOCKED_BY_CLASSIFICATION"
    FAILED_EXPLANATION = "FAILED_EXPLANATION"


class ConfidenceExecutionStatus(str, Enum):
    """Execution status for ConfidenceAgent."""
    SUCCESS = "SUCCESS"
    BLOCKED_BY_CLASSIFICATION = "BLOCKED_BY_CLASSIFICATION"
    FAILED_CONFIDENCE = "FAILED_CONFIDENCE"


class ConfidenceStatus(str, Enum):
    """Confidence tier determined by ConfidenceAgent."""
    HIGH = "HIGH"
    MODERATE = "MODERATE"
    LOW = "LOW"
    UNAVAILABLE = "UNAVAILABLE"


class ScreeningStatus(str, Enum):
    """Overall workflow screening status enumeration."""
    SCREENING_COMPLETED = "SCREENING_COMPLETED"
    SCREENING_COMPLETED_WITH_WARNINGS = "SCREENING_COMPLETED_WITH_WARNINGS"
    IMAGE_REJECTED = "IMAGE_REJECTED"
    CLASSIFICATION_FAILED = "CLASSIFICATION_FAILED"
    CLASSIFICATION_COMPLETED_CONFIDENCE_UNAVAILABLE = "CLASSIFICATION_COMPLETED_CONFIDENCE_UNAVAILABLE"
    CLASSIFICATION_COMPLETED_EXPLANATION_UNAVAILABLE = "CLASSIFICATION_COMPLETED_EXPLANATION_UNAVAILABLE"
    SCREENING_FAILED = "SCREENING_FAILED"


class WorkflowStatus(str, Enum):
    """Execution status for the central workflow controller."""
    SUCCESS = "SUCCESS"
    SUCCESS_WITH_WARNINGS = "SUCCESS_WITH_WARNINGS"
    IMAGE_REJECTED = "IMAGE_REJECTED"
    CLASSIFICATION_FAILED = "CLASSIFICATION_FAILED"
    PARTIAL_SUCCESS = "PARTIAL_SUCCESS"
    REPORT_GENERATION_FAILED = "REPORT_GENERATION_FAILED"
    WORKFLOW_FAILED = "WORKFLOW_FAILED"


@dataclass
class QualityReport:
    """Standardized output report produced by ImageQualityAgent.
    
    Attributes:
        image_id: Identifier of the analyzed image.
        blur_variance: Variance of Laplacian on the green retinal channel (None if invalid).
        blur_status: Categorical blur assessment (SHARP, BORDERLINE_BLUR, EXCESSIVE_BLUR, INVALID_INPUT).
        mean_retinal_intensity: Mean grayscale intensity across retinal pixels (None if invalid).
        exposure_status: Categorical exposure assessment (NORMAL_EXPOSURE, BORDERLINE_*, SEVERELY_*, INVALID_INPUT).
        overall_status: Overall decision status (PASS, BORDERLINE, REJECT, INVALID_INPUT).
        continue_automated_grading: Boolean flag whether automated DR grading should proceed.
        quality_warnings: List of warning strings when quality is borderline.
        rejection_reason: Structured textual explanation if grading is rejected (None if continuing).
    """
    image_id: str
    blur_variance: Optional[float]
    blur_status: str
    mean_retinal_intensity: Optional[float]
    exposure_status: str
    overall_status: str
    continue_automated_grading: bool
    quality_warnings: List[str] = field(default_factory=list)
    rejection_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert report to standard serializable dictionary."""
        return asdict(self)


@dataclass
class ClassificationReport:
    """Standardized output report produced by DRClassificationAgent.
    
    Attributes:
        image_id: Identifier of the evaluated fundus image.
        status: Execution status (SUCCESS, BLOCKED_BY_QUALITY, FAILED_CLASSIFICATION).
        predicted_grade: Integer severity index 0..4 (None if blocked or failed).
        predicted_grade_label: Clinical severity label (None if blocked or failed).
        confidence: Maximum class softmax probability as a percentage 0..100% (None if blocked/failed).
        class_probabilities: Mapping from grade name to probability float (empty if blocked/failed).
        model_name: Name of the neural network architecture.
        model_checkpoint: Path to the checkpoint weights loaded for inference.
        device: Computational device used for inference ('cpu' or 'cuda').
        quality_status: Quality status from upstream QualityReport (e.g. PASS, BORDERLINE, REJECT).
        quality_warnings: Upstream quality warning messages preserved for clinical review.
        error_message: Detailed diagnostic error message if blocked or failed.
    """
    image_id: str
    status: str
    predicted_grade: Optional[int] = None
    predicted_grade_label: Optional[str] = None
    confidence: Optional[float] = None
    class_probabilities: Dict[str, float] = field(default_factory=dict)
    model_name: str = "vit_tiny_patch16_224.augreg_in21k_ft_in1k"
    model_checkpoint: Optional[str] = None
    device: str = "cpu"
    quality_status: Optional[str] = None
    quality_warnings: List[str] = field(default_factory=list)
    error_message: Optional[str] = None

    @property
    def predicted_label(self) -> Optional[str]:
        """Backward compatibility alias for predicted_grade_label."""
        return self.predicted_grade_label

    @property
    def confidence_score(self) -> Optional[float]:
        """Backward compatibility alias returning confidence in [0, 1]."""
        return (self.confidence / 100.0) if self.confidence is not None else None

    def get_probability(self, grade: Any) -> Optional[float]:
        """Helper to safely query probability by integer grade, name, or key prefix."""
        if not self.class_probabilities:
            return None
        grade_str = str(grade).strip()
        for k, v in self.class_probabilities.items():
            if k == grade_str or k.startswith(f"Grade {grade_str} ") or grade_str in k:
                return v
        return None

    def to_dict(self) -> Dict[str, Any]:
        """Convert report to standard serializable dictionary."""
        d = asdict(self)
        d["predicted_label"] = self.predicted_label
        d["confidence_score"] = self.confidence_score
        return d


@dataclass
class ExplanationReport:
    """Standardized output produced by ExplainabilityAgent.
    
    Attributes:
        image_id: Unique identifier of the analyzed image.
        status: Execution status (SUCCESS, BLOCKED_BY_CLASSIFICATION, FAILED_EXPLANATION).
        predicted_grade: Integer severity index from upstream classification (0..4).
        predicted_grade_label: Clinical description of predicted grade.
        confidence: Upstream classification confidence percentage (0..100%).
        attention_map_path: Path to saved raw/normalized attention map.
        heatmap_path: Path to saved color heatmap visualization.
        overlay_path: Path to saved blended heatmap overlay.
        model_name: ViT architecture descriptor.
        model_checkpoint: Checkpoint path loaded for inference.
        method: Explainability method used (default: "Attention Rollout").
        execution_device: Compute device ('cuda' or 'cpu').
        error_message: Detailed diagnostic error message if blocked or failed.
        top_attended_regions: Optional list of attended coordinate boxes.
    """
    image_id: str
    status: str
    predicted_grade: Optional[int] = None
    predicted_grade_label: Optional[str] = None
    confidence: Optional[float] = None
    attention_map_path: Optional[str] = None
    heatmap_path: Optional[str] = None
    overlay_path: Optional[str] = None
    model_name: str = "vit_tiny_patch16_224.augreg_in21k_ft_in1k"
    model_checkpoint: Optional[str] = None
    method: str = "Attention Rollout"
    execution_device: str = "cpu"
    error_message: Optional[str] = None
    top_attended_regions: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ConfidenceReport:
    """Standardized output produced by ConfidenceAgent.

    Attributes:
        image_id: Unique identifier of the evaluated retinal image.
        status: Execution status (SUCCESS, BLOCKED_BY_CLASSIFICATION, FAILED_CONFIDENCE).
        predicted_grade: Integer severity index from upstream classification (0..4).
        predicted_grade_label: Severity description of predicted grade.
        confidence_score: Maximum softmax probability in [0.0, 1.0].
        second_highest_probability: Second highest softmax probability in [0.0, 1.0].
        second_highest_grade: Integer severity index of the runner-up grade (0..4).
        second_highest_grade_label: Severity description of the runner-up grade.
        confidence_margin: Difference (confidence_score - second_highest_probability) in [0.0, 1.0].
        confidence_status: Confidence tier (HIGH, MODERATE, LOW, UNAVAILABLE).
        requires_human_review: Boolean flag indicating whether human review is flagged.
        review_reason: Descriptive rationale for confidence status and human review decision.
        thresholds_used: Dictionary capturing the configured confidence and margin thresholds.
        error_message: Detailed diagnostic error message if blocked or failed.
    """
    image_id: str
    status: str
    predicted_grade: Optional[int] = None
    predicted_grade_label: Optional[str] = None
    confidence_score: Optional[float] = None
    second_highest_probability: Optional[float] = None
    second_highest_grade: Optional[int] = None
    second_highest_grade_label: Optional[str] = None
    confidence_margin: Optional[float] = None
    confidence_status: str = ConfidenceStatus.UNAVAILABLE.value
    requires_human_review: bool = True
    review_reason: Optional[str] = None
    thresholds_used: Dict[str, float] = field(default_factory=dict)
    error_message: Optional[str] = None

    @property
    def confidence_pct(self) -> Optional[float]:
        """Returns maximum softmax probability as percentage 0..100."""
        return round(self.confidence_score * 100.0, 4) if self.confidence_score is not None else None

    def to_dict(self) -> Dict[str, Any]:
        """Convert report to standard serializable dictionary."""
        d = asdict(self)
        d["confidence_pct"] = self.confidence_pct
        return d


@dataclass
class ScreeningReport:
    """Consolidated final screening report assembled by ScreeningReportAgent.
    
    Attributes:
        report_id: Unique identifier for the screening report.
        image_id: Identifier of the evaluated retinal photograph.
        created_at: ISO 8601 timestamp of report creation.
        overall_status: Overall screening status (ScreeningStatus enum value).
        quality_assessment: Optional QualityReport from ImageQualityAgent.
        classification_result: Optional ClassificationReport from DRClassificationAgent.
        confidence_result: Optional ConfidenceReport from ConfidenceAgent.
        explainability_result: Legacy optional ExplanationReport (unused in active 4-agent workflow).
        warnings: Aggregated list of warnings across upstream agents and consistency checks.
        limitations: List of standard non-clinical limitations and disclaimers.
        json_path: Path to serialized JSON report on disk (None if not saved).
        markdown_path: Path to rendered Markdown report on disk (None if not saved).
        error_message: Error description if screening or report generation failed.
    """
    report_id: str = ""
    image_id: str = ""
    created_at: str = ""
    overall_status: str = "SCREENING_COMPLETED"
    quality_assessment: Optional[QualityReport] = None
    classification_result: Optional[ClassificationReport] = None
    confidence_result: Optional[ConfidenceReport] = None
    explainability_result: Optional[ExplanationReport] = None
    warnings: List[str] = field(default_factory=list)
    limitations: List[str] = field(default_factory=list)
    json_path: Optional[str] = None
    markdown_path: Optional[str] = None
    error_message: Optional[str] = None

    # Backward compatibility attributes/aliases
    classification: Optional[ClassificationReport] = None
    confidence_assessment: Optional[ConfidenceReport] = None
    explanation: Optional[ExplanationReport] = None
    screening_status: Optional[str] = None
    clinical_summary: str = ""

    def __post_init__(self) -> None:
        """Synchronize aliases and canonical fields."""
        if self.classification is not None and self.classification_result is None:
            self.classification_result = self.classification
        elif self.classification_result is not None and self.classification is None:
            self.classification = self.classification_result

        if self.confidence_assessment is not None and self.confidence_result is None:
            self.confidence_result = self.confidence_assessment
        elif self.confidence_result is not None and self.confidence_assessment is None:
            self.confidence_assessment = self.confidence_result

        if self.explanation is not None and self.explainability_result is None:
            self.explainability_result = self.explanation
        elif self.explainability_result is not None and self.explanation is None:
            self.explanation = self.explainability_result

        if self.screening_status is not None and (self.overall_status == "SCREENING_COMPLETED" or not self.overall_status):
            self.overall_status = self.screening_status
        elif self.overall_status and not self.screening_status:
            self.screening_status = self.overall_status

    def to_dict(self) -> Dict[str, Any]:
        """Convert report to standard serializable dictionary."""
        d = asdict(self)
        if self.quality_assessment is not None:
            d["quality_assessment"] = self.quality_assessment.to_dict()
        if self.classification_result is not None:
            d["classification_result"] = self.classification_result.to_dict()
            d["classification"] = d["classification_result"]
        if self.confidence_result is not None:
            d["confidence_result"] = self.confidence_result.to_dict()
            d["confidence_assessment"] = d["confidence_result"]
        if self.explainability_result is not None:
            d["explainability_result"] = self.explainability_result.to_dict()
            d["explanation"] = d["explainability_result"]
        d["screening_status"] = self.overall_status
        return d


@dataclass
class WorkflowResult:
    """Comprehensive execution result produced by WorkflowController.
    
    Attributes:
        workflow_id: Unique identifier for this workflow execution run.
        image_id: Identifier of the evaluated retinal photograph.
        workflow_status: Overall controller-level status (WorkflowStatus enum value).
        quality_report: Structured QualityReport from ImageQualityAgent (if executed).
        classification_report: Structured ClassificationReport from DRClassificationAgent (if executed).
        confidence_report: Structured ConfidenceReport from ConfidenceAgent (if executed).
        screening_report: Consolidated ScreeningReport from ScreeningReportAgent (if executed).
        executed_agents: Ordered list of agent names successfully executed.
        skipped_agents: Mapping of skipped agent names to the reason for skipping.
        warnings: Aggregated list of warnings collected across all stages.
        error_message: Detailed diagnostic error message if any stage or workflow failed.
        execution_trace: Chronological trace lines documenting step-by-step progress.
        start_time: ISO 8601 start timestamp.
        end_time: ISO 8601 end timestamp.
        duration_seconds: Execution duration in seconds.
    """
    workflow_id: str
    image_id: str
    workflow_status: str
    quality_report: Optional[QualityReport] = None
    classification_report: Optional[ClassificationReport] = None
    confidence_report: Optional[ConfidenceReport] = None
    screening_report: Optional[ScreeningReport] = None
    executed_agents: List[str] = field(default_factory=list)
    skipped_agents: Dict[str, str] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    error_message: Optional[str] = None
    execution_trace: List[str] = field(default_factory=list)
    start_time: str = ""
    end_time: str = ""
    duration_seconds: float = 0.0

    def get_trace_text(self) -> str:
        """Returns the human-readable workflow execution trace."""
        lines = [
            f"Workflow ID: {self.workflow_id}",
            f"Image ID: {self.image_id}",
            "",
        ]
        for step in self.execution_trace:
            lines.append(step)
        lines.append("")
        lines.append(f"Final Workflow Status: {self.workflow_status}")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        """Convert result to standard serializable dictionary."""
        d = asdict(self)
        if self.quality_report is not None:
            d["quality_report"] = self.quality_report.to_dict()
        if self.classification_report is not None:
            d["classification_report"] = self.classification_report.to_dict()
        if self.confidence_report is not None:
            d["confidence_report"] = self.confidence_report.to_dict()
        if self.screening_report is not None:
            d["screening_report"] = self.screening_report.to_dict()
        return d

