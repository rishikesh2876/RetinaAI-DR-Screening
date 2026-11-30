"""Orchestration package for RetinaAI screening pipeline.

Provides the central multi-agent workflow controller coordinating:
1. ImageQualityAgent
2. DRClassificationAgent
3. ConfidenceAgent
4. ScreeningReportAgent
"""

from src.orchestration.workflow_controller import WorkflowController

__all__ = ["WorkflowController"]
