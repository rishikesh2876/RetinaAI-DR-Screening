"""HTML status badges and label formatting utilities for RetinaAI frontend."""

from typing import Optional


def get_grade_badge(grade: Optional[int], label: Optional[str] = None) -> str:
    """Renders a styled HTML badge for DR severity grades (0-4)."""
    if grade is None:
        return '<span class="badge badge-neutral">Not Graded</span>'
    
    color_map = {
        0: {"bg": "rgba(16, 185, 129, 0.15)", "text": "#10B981", "border": "#10B981", "default": "Grade 0 (No DR)"},
        1: {"bg": "rgba(56, 189, 248, 0.15)", "text": "#38BDF8", "border": "#38BDF8", "default": "Grade 1 (Mild NPDR)"},
        2: {"bg": "rgba(245, 158, 11, 0.15)", "text": "#F59E0B", "border": "#F59E0B", "default": "Grade 2 (Moderate NPDR)"},
        3: {"bg": "rgba(249, 115, 22, 0.15)", "text": "#F97316", "border": "#F97316", "default": "Grade 3 (Severe NPDR)"},
        4: {"bg": "rgba(239, 68, 68, 0.15)", "text": "#EF4444", "border": "#EF4444", "default": "Grade 4 (Proliferative DR)"},
    }
    
    cfg = color_map.get(grade, {"bg": "rgba(148, 163, 184, 0.15)", "text": "#94A3B8", "border": "#94A3B8", "default": f"Grade {grade}"})
    text = label if label else cfg["default"]
    
    return (
        f'<span style="background-color: {cfg["bg"]}; color: {cfg["text"]}; '
        f'border: 1px solid {cfg["border"]}; padding: 3px 10px; border-radius: 9999px; '
        f'font-size: 0.82rem; font-weight: 600; letter-spacing: 0.02em; display: inline-block;">'
        f'{text}</span>'
    )


def get_quality_badge(status: Optional[str]) -> str:
    """Renders a styled HTML badge for Image Quality Agent status."""
    if not status:
        return '<span class="badge badge-neutral">Unknown</span>'
    
    s = status.upper()
    if s == "PASS":
        return (
            '<span style="background-color: rgba(16, 185, 129, 0.15); color: #10B981; '
            'border: 1px solid #10B981; padding: 3px 10px; border-radius: 9999px; '
            'font-size: 0.82rem; font-weight: 600;">PASS</span>'
        )
    elif s == "BORDERLINE":
        return (
            '<span style="background-color: rgba(245, 158, 11, 0.15); color: #F59E0B; '
            'border: 1px solid #F59E0B; padding: 3px 10px; border-radius: 9999px; '
            'font-size: 0.82rem; font-weight: 600;">BORDERLINE</span>'
        )
    elif s in ("REJECT", "FAIL", "INVALID_INPUT"):
        return (
            '<span style="background-color: rgba(239, 68, 68, 0.15); color: #EF4444; '
            'border: 1px solid #EF4444; padding: 3px 10px; border-radius: 9999px; '
            'font-size: 0.82rem; font-weight: 600;">REJECTED</span>'
        )
    else:
        return (
            f'<span style="background-color: rgba(148, 163, 184, 0.15); color: #94A3B8; '
            f'border: 1px solid #94A3B8; padding: 3px 10px; border-radius: 9999px; '
            f'font-size: 0.82rem; font-weight: 600;">{status}</span>'
        )


def get_agent_status_badge(status: str = "ONLINE") -> str:
    """Renders a status pill for backend agents."""
    s = status.upper()
    if s in ("ONLINE", "READY", "ACTIVE", "SUCCESS"):
        dot_color = "#10B981"
        bg_color = "rgba(16, 185, 129, 0.12)"
        text_color = "#34D399"
    elif s in ("STANDBY", "BORDERLINE", "WARNING"):
        dot_color = "#F59E0B"
        bg_color = "rgba(245, 158, 11, 0.12)"
        text_color = "#FBBF24"
    else:
        dot_color = "#EF4444"
        bg_color = "rgba(239, 68, 68, 0.12)"
        text_color = "#F87171"
        
    return (
        f'<span style="display: inline-flex; align-items: center; gap: 6px; '
        f'background-color: {bg_color}; color: {text_color}; '
        f'padding: 3px 10px; border-radius: 9999px; font-size: 0.78rem; font-weight: 600;">'
        f'<span style="width: 7px; height: 7px; border-radius: 50%; background-color: {dot_color}; '
        f'box-shadow: 0 0 6px {dot_color}; display: inline-block;"></span>{status}</span>'
    )


def get_workflow_status_badge(status: Optional[str]) -> str:
    """Renders a styled HTML badge for WorkflowStatus."""
    if not status:
        return '<span class="badge badge-neutral">UNKNOWN</span>'
    
    s = status.upper()
    if s == "SUCCESS":
        return (
            '<span style="background-color: rgba(16, 185, 129, 0.15); color: #10B981; '
            'border: 1px solid #10B981; padding: 4px 12px; border-radius: 9999px; '
            'font-size: 0.85rem; font-weight: 700; letter-spacing: 0.03em;">SUCCESS</span>'
        )
    elif s in ("SUCCESS_WITH_WARNINGS", "PARTIAL_SUCCESS", "REPORT_GENERATION_FAILED"):
        return (
            f'<span style="background-color: rgba(245, 158, 11, 0.15); color: #F59E0B; '
            f'border: 1px solid #F59E0B; padding: 4px 12px; border-radius: 9999px; '
            f'font-size: 0.85rem; font-weight: 700; letter-spacing: 0.03em;">{status}</span>'
        )
    elif s in ("IMAGE_REJECTED", "CLASSIFICATION_FAILED", "WORKFLOW_FAILED"):
        return (
            f'<span style="background-color: rgba(239, 68, 68, 0.15); color: #EF4444; '
            f'border: 1px solid #EF4444; padding: 4px 12px; border-radius: 9999px; '
            f'font-size: 0.85rem; font-weight: 700; letter-spacing: 0.03em;">{status}</span>'
        )
    else:
        return (
            f'<span style="background-color: rgba(148, 163, 184, 0.15); color: #94A3B8; '
            f'border: 1px solid #94A3B8; padding: 4px 12px; border-radius: 9999px; '
            f'font-size: 0.85rem; font-weight: 700; letter-spacing: 0.03em;">{status}</span>'
        )


def get_confidence_badge(status: Optional[str]) -> str:
    """Renders a styled HTML badge for ConfidenceAgent status (HIGH, MODERATE, LOW, UNAVAILABLE)."""
    if not status:
        return '<span style="background-color: rgba(148, 163, 184, 0.15); color: #94A3B8; border: 1px solid #94A3B8; padding: 3px 10px; border-radius: 9999px; font-size: 0.82rem; font-weight: 600;">UNAVAILABLE</span>'

    s = status.upper()
    if s == "HIGH":
        return (
            '<span style="background-color: rgba(16, 185, 129, 0.15); color: #10B981; '
            'border: 1px solid #10B981; padding: 3px 10px; border-radius: 9999px; '
            'font-size: 0.82rem; font-weight: 700;">HIGH CONFIDENCE</span>'
        )
    elif s == "MODERATE":
        return (
            '<span style="background-color: rgba(245, 158, 11, 0.15); color: #F59E0B; '
            'border: 1px solid #F59E0B; padding: 3px 10px; border-radius: 9999px; '
            'font-size: 0.82rem; font-weight: 700;">MODERATE CONFIDENCE</span>'
        )
    elif s == "LOW":
        return (
            '<span style="background-color: rgba(239, 68, 68, 0.15); color: #EF4444; '
            'border: 1px solid #EF4444; padding: 3px 10px; border-radius: 9999px; '
            'font-size: 0.82rem; font-weight: 700;">LOW CONFIDENCE</span>'
        )
    else:
        return (
            f'<span style="background-color: rgba(148, 163, 184, 0.15); color: #94A3B8; '
            f'border: 1px solid #94A3B8; padding: 3px 10px; border-radius: 9999px; '
            f'font-size: 0.82rem; font-weight: 600;">{s}</span>'
        )


def get_human_review_badge(requires_review: Optional[bool]) -> str:
    """Renders a styled HTML badge indicating human review requirement."""
    if requires_review is True:
        return (
            '<span style="background-color: rgba(239, 68, 68, 0.15); color: #EF4444; '
            'border: 1px solid #EF4444; padding: 3px 10px; border-radius: 9999px; '
            'font-size: 0.82rem; font-weight: 700;">HUMAN REVIEW REQUIRED</span>'
        )
    elif requires_review is False:
        return (
            '<span style="background-color: rgba(16, 185, 129, 0.15); color: #10B981; '
            'border: 1px solid #10B981; padding: 3px 10px; border-radius: 9999px; '
            'font-size: 0.82rem; font-weight: 600;">NO REVIEW FLAG</span>'
        )
    else:
        return (
            '<span style="background-color: rgba(148, 163, 184, 0.15); color: #94A3B8; '
            'border: 1px solid #94A3B8; padding: 3px 10px; border-radius: 9999px; '
            'font-size: 0.82rem; font-weight: 600;">UNKNOWN</span>'
        )
