"""Central Workflow Controller for RetinaAI Multi-Agent Screening Pipeline.

Orchestrates the sequential, conditional execution of the four specialist agents:
1. ImageQualityAgent
2. DRClassificationAgent
3. ConfidenceAgent
4. ScreeningReportAgent

Enforces strict conditional branching:
- Quality REJECT / INVALID_INPUT -> Skips Classification & Confidence; produces IMAGE_REJECTED report.
- Classification FAILED -> Skips Confidence; produces CLASSIFICATION_FAILED report.
- Confidence FAILED -> Handled safely (never silently marked HIGH; requires_human_review=True); preserves classification in PARTIAL_SUCCESS report.
- Full Dependency Injection enables pure synthetic verification without model weights or GPU inference.
"""

from datetime import datetime, timezone
from pathlib import Path
import time
from typing import Optional, List, Dict, Any, Union
import uuid

import numpy as np
from PIL import Image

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
from src.utils.logger import get_logger

logger = get_logger("WorkflowController")


class WorkflowController:
    """Central orchestrator coordinating the four-agent retinal screening workflow.

    Attributes:
        quality_agent: Specialist agent for blur and exposure assessment.
        classification_agent: Specialist agent for ViT-Tiny DR grading.
        confidence_agent: Specialist agent for softmax confidence & top-two margin evaluation.
        screening_report_agent: Specialist agent for JSON/Markdown report consolidation.
        output_dir: Directory for workflow reports and verification artifacts.
    """

    def __init__(
        self,
        quality_agent: Optional[Any] = None,
        classification_agent: Optional[Any] = None,
        confidence_agent: Optional[Any] = None,
        screening_report_agent: Optional[Any] = None,
        output_dir: Union[str, Path] = "outputs/agentic/workflow_verification",
        auto_instantiate_defaults: bool = False,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.auto_instantiate_defaults = auto_instantiate_defaults

        # Injected or lazily instantiated specialist agents
        self._quality_agent = quality_agent
        self._classification_agent = classification_agent
        self._confidence_agent = confidence_agent
        self._screening_report_agent = screening_report_agent

        if auto_instantiate_defaults:
            self._ensure_default_agents()

    def _ensure_default_agents(self) -> None:
        """Lazily instantiates default production agent implementations if not injected."""
        if self._quality_agent is None:
            from src.agents.image_quality_agent import ImageQualityAgent
            self._quality_agent = ImageQualityAgent()

        if self._classification_agent is None:
            from src.agents.classification_agent import DRClassificationAgent
            self._classification_agent = DRClassificationAgent()

        if self._confidence_agent is None:
            from src.agents.confidence_agent import ConfidenceAgent
            self._confidence_agent = ConfidenceAgent()

        if self._screening_report_agent is None:
            from src.agents.screening_report_agent import ScreeningReportAgent
            self._screening_report_agent = ScreeningReportAgent(output_dir=self.output_dir)

    @property
    def quality_agent(self) -> Any:
        if self._quality_agent is None:
            if self.auto_instantiate_defaults:
                self._ensure_default_agents()
            else:
                raise RuntimeError("ImageQualityAgent is not injected or initialized.")
        return self._quality_agent

    @property
    def classification_agent(self) -> Any:
        if self._classification_agent is None:
            if self.auto_instantiate_defaults:
                self._ensure_default_agents()
            else:
                raise RuntimeError("DRClassificationAgent is not injected or initialized.")
        return self._classification_agent

    @property
    def confidence_agent(self) -> Any:
        if self._confidence_agent is None:
            if self.auto_instantiate_defaults:
                self._ensure_default_agents()
            else:
                raise RuntimeError("ConfidenceAgent is not injected or initialized.")
        return self._confidence_agent

    @property
    def screening_report_agent(self) -> Any:
        if self._screening_report_agent is None:
            if self.auto_instantiate_defaults:
                self._ensure_default_agents()
            else:
                raise RuntimeError("ScreeningReportAgent is not injected or initialized.")
        return self._screening_report_agent

    def run_screening(
        self,
        image_input: Union[str, Path, np.ndarray, Image.Image],
        image_id: Optional[str] = None,
        save_reports: bool = True,
    ) -> WorkflowResult:
        """Executes the complete end-to-end four-agent screening workflow.

        Sequence:
        1. ImageQualityAgent
        2. DRClassificationAgent
        3. ConfidenceAgent
        4. ScreeningReportAgent

        Args:
            image_input: Fundus image (Path, str, numpy array, PIL Image).
            image_id: Optional unique identifier for the subject/image.
            save_reports: Whether to save JSON and Markdown reports to disk.

        Returns:
            WorkflowResult containing all reports, execution trace, and status.
        """
        start_counter = time.perf_counter()
        start_time_iso = datetime.now(timezone.utc).isoformat()
        workflow_id = f"wf_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"

        # Resolve image identifier
        resolved_id = image_id
        if resolved_id is None:
            if isinstance(image_input, (str, Path)):
                resolved_id = Path(image_input).stem
            else:
                resolved_id = "synthetic_image"

        executed_agents: List[str] = []
        skipped_agents: Dict[str, str] = {}
        warnings: List[str] = []
        execution_trace: List[str] = []
        error_message: Optional[str] = None
        workflow_status: Optional[str] = None

        quality_report: Optional[QualityReport] = None
        classification_report: Optional[ClassificationReport] = None
        confidence_report: Optional[ConfidenceReport] = None
        screening_report: Optional[ScreeningReport] = None

        logger.info(f"Starting workflow {workflow_id} for image '{resolved_id}'")

        # =====================================================================
        # STAGE 1: Image Quality Agent
        # =====================================================================
        try:
            quality_report = self.quality_agent.assess_image(image_input, image_id=resolved_id)
            executed_agents.append("ImageQualityAgent")
            q_status = quality_report.overall_status
            execution_trace.append(f"1. Image Quality Agent: EXECUTED - {q_status}")

            if quality_report.quality_warnings:
                for w in quality_report.quality_warnings:
                    if w not in warnings:
                        warnings.append(w)

        except Exception as e:
            err_text = f"Quality assessment failed with exception: {e}"
            logger.error(f"[{workflow_id}] {err_text}")
            executed_agents.append("ImageQualityAgent (FAILED)")
            execution_trace.append(f"1. Image Quality Agent: FAILED - Exception: {e}")
            skipped_agents["DRClassificationAgent"] = "QUALITY_AGENT_EXCEPTION"
            skipped_agents["ConfidenceAgent"] = "QUALITY_AGENT_EXCEPTION"
            execution_trace.append("2. DR Classification Agent: SKIPPED - QUALITY_AGENT_EXCEPTION")
            execution_trace.append("3. Confidence Agent: SKIPPED - QUALITY_AGENT_EXCEPTION")

            screening_report = self._safe_generate_report(
                quality_report=None,
                classification_report=None,
                confidence_report=None,
                image_id=resolved_id,
                save_reports=save_reports,
                executed_agents=executed_agents,
                execution_trace=execution_trace,
            )

            end_counter = time.perf_counter()
            return WorkflowResult(
                workflow_id=workflow_id,
                image_id=resolved_id,
                workflow_status=WorkflowStatus.WORKFLOW_FAILED.value,
                quality_report=None,
                classification_report=None,
                confidence_report=None,
                screening_report=screening_report,
                executed_agents=executed_agents,
                skipped_agents=skipped_agents,
                warnings=warnings,
                error_message=err_text,
                execution_trace=execution_trace,
                start_time=start_time_iso,
                end_time=datetime.now(timezone.utc).isoformat(),
                duration_seconds=round(end_counter - start_counter, 4),
            )

        # =====================================================================
        # CONDITIONAL BRANCH: Image Quality Decision
        # =====================================================================
        can_grade = quality_report.continue_automated_grading
        is_rejected = not can_grade or quality_report.overall_status in (
            OverallQualityStatus.REJECT.value,
            OverallQualityStatus.INVALID_INPUT.value,
        )

        if is_rejected:
            skip_reason = f"QUALITY_{quality_report.overall_status}"
            skipped_agents["DRClassificationAgent"] = skip_reason
            skipped_agents["ConfidenceAgent"] = "CLASSIFICATION_NOT_EXECUTED"
            execution_trace.append(f"2. DR Classification Agent: SKIPPED - {skip_reason}")
            execution_trace.append("3. Confidence Agent: SKIPPED - CLASSIFICATION_NOT_EXECUTED")

            screening_report = self._safe_generate_report(
                quality_report=quality_report,
                classification_report=None,
                confidence_report=None,
                image_id=resolved_id,
                save_reports=save_reports,
                executed_agents=executed_agents,
                execution_trace=execution_trace,
            )

            workflow_status = WorkflowStatus.IMAGE_REJECTED.value
            end_counter = time.perf_counter()
            return WorkflowResult(
                workflow_id=workflow_id,
                image_id=resolved_id,
                workflow_status=workflow_status,
                quality_report=quality_report,
                classification_report=None,
                confidence_report=None,
                screening_report=screening_report,
                executed_agents=executed_agents,
                skipped_agents=skipped_agents,
                warnings=warnings,
                error_message=quality_report.rejection_reason or "Automated grading rejected due to quality.",
                execution_trace=execution_trace,
                start_time=start_time_iso,
                end_time=datetime.now(timezone.utc).isoformat(),
                duration_seconds=round(end_counter - start_counter, 4),
            )

        # =====================================================================
        # STAGE 2: DR Classification Agent
        # =====================================================================
        try:
            classification_report = self.classification_agent.classify_image(
                image_input,
                quality_report=quality_report,
                image_id=resolved_id,
            )
            executed_agents.append("DRClassificationAgent")
            c_status = classification_report.status
            execution_trace.append(f"2. DR Classification Agent: EXECUTED - {c_status}")

            if classification_report.quality_warnings:
                for w in classification_report.quality_warnings:
                    if w not in warnings:
                        warnings.append(w)

        except Exception as e:
            err_text = f"DR Classification failed with exception: {e}"
            logger.error(f"[{workflow_id}] {err_text}")
            executed_agents.append("DRClassificationAgent (FAILED)")
            execution_trace.append(f"2. DR Classification Agent: FAILED - Exception: {e}")
            skipped_agents["ConfidenceAgent"] = "CLASSIFICATION_AGENT_EXCEPTION"
            execution_trace.append("3. Confidence Agent: SKIPPED - CLASSIFICATION_AGENT_EXCEPTION")

            screening_report = self._safe_generate_report(
                quality_report=quality_report,
                classification_report=None,
                confidence_report=None,
                image_id=resolved_id,
                save_reports=save_reports,
                executed_agents=executed_agents,
                execution_trace=execution_trace,
            )

            end_counter = time.perf_counter()
            return WorkflowResult(
                workflow_id=workflow_id,
                image_id=resolved_id,
                workflow_status=WorkflowStatus.WORKFLOW_FAILED.value,
                quality_report=quality_report,
                classification_report=None,
                confidence_report=None,
                screening_report=screening_report,
                executed_agents=executed_agents,
                skipped_agents=skipped_agents,
                warnings=warnings,
                error_message=err_text,
                execution_trace=execution_trace,
                start_time=start_time_iso,
                end_time=datetime.now(timezone.utc).isoformat(),
                duration_seconds=round(end_counter - start_counter, 4),
            )

        # =====================================================================
        # CONDITIONAL BRANCH: Classification Outcome
        # =====================================================================
        if classification_report.status != ClassificationStatus.SUCCESS.value:
            skip_reason = f"CLASSIFICATION_{classification_report.status}"
            skipped_agents["ConfidenceAgent"] = skip_reason
            execution_trace.append(f"3. Confidence Agent: SKIPPED - {skip_reason}")

            screening_report = self._safe_generate_report(
                quality_report=quality_report,
                classification_report=classification_report,
                confidence_report=None,
                image_id=resolved_id,
                save_reports=save_reports,
                executed_agents=executed_agents,
                execution_trace=execution_trace,
            )

            workflow_status = WorkflowStatus.CLASSIFICATION_FAILED.value
            end_counter = time.perf_counter()
            return WorkflowResult(
                workflow_id=workflow_id,
                image_id=resolved_id,
                workflow_status=workflow_status,
                quality_report=quality_report,
                classification_report=classification_report,
                confidence_report=None,
                screening_report=screening_report,
                executed_agents=executed_agents,
                skipped_agents=skipped_agents,
                warnings=warnings,
                error_message=classification_report.error_message or "Classification did not succeed.",
                execution_trace=execution_trace,
                start_time=start_time_iso,
                end_time=datetime.now(timezone.utc).isoformat(),
                duration_seconds=round(end_counter - start_counter, 4),
            )

        # =====================================================================
        # STAGE 3: Confidence Agent
        # =====================================================================
        try:
            confidence_report = self.confidence_agent.evaluate_confidence(
                classification_report=classification_report,
                image_id=resolved_id,
            )
            executed_agents.append("ConfidenceAgent")
            cf_exec_status = confidence_report.status
            cf_tier = confidence_report.confidence_status
            execution_trace.append(
                f"3. Confidence Agent: EXECUTED - {cf_exec_status} ({cf_tier}, review={confidence_report.requires_human_review})"
            )

            if cf_exec_status != ConfidenceExecutionStatus.SUCCESS.value:
                warnings.append(
                    f"Confidence assessment unavailable: {confidence_report.error_message or cf_exec_status}"
                )
                # Ensure failed confidence never silently defaults to HIGH
                if confidence_report.confidence_status == ConfidenceStatus.HIGH.value:
                    confidence_report.confidence_status = ConfidenceStatus.UNAVAILABLE.value
                confidence_report.requires_human_review = True
            elif cf_tier == ConfidenceStatus.LOW.value or confidence_report.requires_human_review:
                warnings.append(
                    f"Human review required ({cf_tier} confidence): {confidence_report.review_reason}"
                )
            elif cf_tier == ConfidenceStatus.MODERATE.value:
                warnings.append(
                    f"Moderate confidence uncertainty: {confidence_report.review_reason}"
                )

        except Exception as e:
            logger.warning(f"[{workflow_id}] ConfidenceAgent raised exception: {e}")
            executed_agents.append("ConfidenceAgent (FAILED)")
            execution_trace.append(f"3. Confidence Agent: FAILED - Exception: {e}")
            warnings.append(f"ConfidenceAgent raised exception: {e}")
            # Fail safely: never silently mark prediction HIGH
            confidence_report = ConfidenceReport(
                image_id=resolved_id,
                status=ConfidenceExecutionStatus.FAILED_CONFIDENCE.value,
                predicted_grade=classification_report.predicted_grade,
                predicted_grade_label=classification_report.predicted_grade_label,
                confidence_status=ConfidenceStatus.UNAVAILABLE.value,
                requires_human_review=True,
                review_reason="Confidence evaluation encountered an unexpected error; human review required.",
                error_message=str(e),
            )

        # =====================================================================
        # STAGE 4: Screening Report Agent
        # =====================================================================
        screening_report = self._safe_generate_report(
            quality_report=quality_report,
            classification_report=classification_report,
            confidence_report=confidence_report,
            image_id=resolved_id,
            save_reports=save_reports,
            executed_agents=executed_agents,
            execution_trace=execution_trace,
        )

        # =====================================================================
        # Final Workflow Status Mapping
        # =====================================================================
        persistence_failed = bool(
            save_reports
            and screening_report is not None
            and (
                screening_report.json_path is None
                or screening_report.markdown_path is None
            )
        )

        if (
            screening_report is None
            or "ScreeningReportAgent (FAILED)" in executed_agents
            or persistence_failed
        ):
            workflow_status = WorkflowStatus.REPORT_GENERATION_FAILED.value

            if persistence_failed and screening_report.error_message:
                error_message = screening_report.error_message
                execution_trace.append(f"4. Screening Report Agent: PERSISTENCE FAILED - {error_message}")
            elif persistence_failed:
                error_message = "Screening report persistence failed (missing JSON or Markdown path)."
                execution_trace.append(f"4. Screening Report Agent: PERSISTENCE FAILED - {error_message}")
            else:
                error_message = (
                    error_message
                    or "ScreeningReportAgent failed to generate final report."
                )
        elif confidence_report is None or confidence_report.status != ConfidenceExecutionStatus.SUCCESS.value:
            workflow_status = WorkflowStatus.PARTIAL_SUCCESS.value
        elif quality_report.overall_status == OverallQualityStatus.BORDERLINE.value or len(warnings) > 0:
            workflow_status = WorkflowStatus.SUCCESS_WITH_WARNINGS.value
        else:
            workflow_status = WorkflowStatus.SUCCESS.value

        end_counter = time.perf_counter()
        logger.info(f"Workflow {workflow_id} completed with status: {workflow_status}")

        return WorkflowResult(
            workflow_id=workflow_id,
            image_id=resolved_id,
            workflow_status=workflow_status,
            quality_report=quality_report,
            classification_report=classification_report,
            confidence_report=confidence_report,
            screening_report=screening_report,
            executed_agents=executed_agents,
            skipped_agents=skipped_agents,
            warnings=warnings,
            error_message=error_message,
            execution_trace=execution_trace,
            start_time=start_time_iso,
            end_time=datetime.now(timezone.utc).isoformat(),
            duration_seconds=round(end_counter - start_counter, 4),
        )

    def _safe_generate_report(
        self,
        quality_report: Optional[QualityReport],
        classification_report: Optional[ClassificationReport],
        confidence_report: Optional[ConfidenceReport],
        image_id: str,
        save_reports: bool,
        executed_agents: List[str],
        execution_trace: List[str],
    ) -> Optional[ScreeningReport]:
        """Safely invokes ScreeningReportAgent without allowing exceptions to propagate."""
        try:
            report = self.screening_report_agent.generate_report(
                quality_report=quality_report,
                classification_report=classification_report,
                confidence_report=confidence_report,
                image_id=image_id,
                save_outputs=save_reports,
            )
            executed_agents.append("ScreeningReportAgent")
            execution_trace.append(f"4. Screening Report Agent: EXECUTED - {report.overall_status}")
            return report
        except Exception as e:
            logger.error(f"ScreeningReportAgent failed with exception: {e}")
            executed_agents.append("ScreeningReportAgent (FAILED)")
            execution_trace.append(f"4. Screening Report Agent: FAILED - Exception: {e}")
            return None
