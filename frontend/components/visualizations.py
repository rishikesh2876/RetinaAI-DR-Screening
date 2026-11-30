"""Visualizations and preview UI components for RetinaAI."""

from pathlib import Path
from typing import Dict, Any, Optional
from PIL import Image
import streamlit as st

from frontend.components.status_badge import (
    get_quality_badge,
    get_grade_badge,
    get_workflow_status_badge,
)


def render_probability_bars(probabilities: Dict[str, float]) -> None:
    """Renders 5-class DR probability distributions with color-coded horizontal progress bars."""
    st.markdown("##### 5-Class Prediction Probability Distribution")
    
    color_map = {
        "0": "#10B981",  # Green - No DR
        "1": "#38BDF8",  # Sky - Mild NPDR
        "2": "#F59E0B",  # Amber - Moderate NPDR
        "3": "#F97316",  # Orange - Severe NPDR
        "4": "#EF4444",  # Red - Proliferative DR
    }
    
    label_map = {
        "0": "Grade 0: No DR",
        "1": "Grade 1: Mild NPDR",
        "2": "Grade 2: Moderate NPDR",
        "3": "Grade 3: Severe NPDR",
        "4": "Grade 4: Proliferative DR",
    }
    
    for grade_str in ["0", "1", "2", "3", "4"]:
        prob = 0.0
        for k, v in probabilities.items():
            if k == grade_str or k.startswith(f"Grade {grade_str}") or f"Grade {grade_str}" in k:
                prob = float(v)
                break
                
        pct = round(prob * 100, 2)
        color = color_map.get(grade_str, "#38BDF8")
        full_label = label_map.get(grade_str, f"Grade {grade_str}")
        
        st.markdown(
            f"""
            <div style="margin-bottom: 9px;">
                <div style="display: flex; justify-content: space-between; font-size: 0.82rem; margin-bottom: 2px;">
                    <span style="color: #CBD5E1;">{full_label}</span>
                    <span style="color: #F8FAFC; font-weight: 600; font-family: monospace;">{pct:.2f}%</span>
                </div>
                <div style="background-color: rgba(255, 255, 255, 0.08); border-radius: 9999px; height: 9px; overflow: hidden;">
                    <div style="background-color: {color}; width: {min(max(pct, 1 if pct > 0 else 0), 100)}%; height: 100%; border-radius: 9999px; transition: width 0.3s ease;"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_image_preview_box(image: Image.Image, caption: str = "Uploaded Retinal Photograph") -> None:
    """Renders a styled image container with dimensional and format metadata."""
    w, h = image.size
    mode = image.mode
    
    st.markdown(
        f"""
        <div style="background-color: #1E293B; border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 12px; padding: 0.85rem; text-align: center; margin-bottom: 8px;">
            <div style="display: flex; justify-content: space-between; font-size: 0.75rem; color: #94A3B8;">
                <span>{caption}</span>
                <span style="font-family: monospace;">{w}×{h} | {mode}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.image(image, use_container_width=True)


def render_workflow_pipeline_stepper(result: Any) -> None:
    """Renders the 4 sequential specialist-agent pipeline stages with actual execution statuses."""
    qr = getattr(result, "quality_report", None)
    cr = getattr(result, "classification_report", None)
    cf = getattr(result, "confidence_report", None)
    sr = getattr(result, "screening_report", None)
    skipped = getattr(result, "skipped_agents", {}) or {}

    # Stage 1: Quality Gatekeeper
    if qr is None:
        q_status, q_color, q_bg = "SKIPPED", "#64748B", "rgba(100, 116, 139, 0.15)"
        q_note = "Not executed"
    elif qr.overall_status == "PASS":
        q_status, q_color, q_bg = "PASSED", "#10B981", "rgba(16, 185, 129, 0.15)"
        q_note = "Grading permitted"
    elif qr.overall_status == "BORDERLINE":
        q_status, q_color, q_bg = "BORDERLINE", "#F59E0B", "rgba(245, 158, 11, 0.15)"
        q_note = "Warnings noted"
    else:
        q_status, q_color, q_bg = "REJECTED", "#EF4444", "rgba(239, 68, 68, 0.15)"
        q_note = "Grading blocked"

    # Stage 2: DR Classification
    if "DRClassificationAgent" in skipped:
        c_status, c_color, c_bg = "BLOCKED", "#EF4444" if qr and not qr.continue_automated_grading else "#64748B", "rgba(239, 68, 68, 0.1)"
        c_note = "Quality gate blocked"
    elif cr is not None and cr.status == "SUCCESS":
        c_status, c_color, c_bg = "COMPLETED", "#10B981", "rgba(16, 185, 129, 0.15)"
        c_note = f"Grade {cr.predicted_grade}: {cr.predicted_grade_label}"
    elif cr is not None and cr.status == "FAILED_CLASSIFICATION":
        c_status, c_color, c_bg = "FAILED", "#EF4444", "rgba(239, 68, 68, 0.15)"
        c_note = "Inference failed"
    else:
        c_status, c_color, c_bg = "SKIPPED", "#64748B", "rgba(100, 116, 139, 0.15)"
        c_note = "Skipped"

    # Stage 3: Confidence Assessment
    if "ConfidenceAgent" in skipped:
        cf_status, cf_color, cf_bg = "BLOCKED", "#64748B", "rgba(100, 116, 139, 0.15)"
        cf_note = "Upstream halted"
    elif cf is not None and cf.status == "SUCCESS":
        tier = cf.confidence_status
        if tier == "HIGH":
            cf_status, cf_color, cf_bg = "HIGH", "#10B981", "rgba(16, 185, 129, 0.15)"
        elif tier == "MODERATE":
            cf_status, cf_color, cf_bg = "MODERATE", "#F59E0B", "rgba(245, 158, 11, 0.15)"
        else:
            cf_status, cf_color, cf_bg = "LOW", "#EF4444", "rgba(239, 68, 68, 0.15)"
        margin_txt = f"{cf.confidence_margin * 100:.1f}%" if cf.confidence_margin is not None else "N/A"
        rev_txt = "Review: YES" if cf.requires_human_review else "Review: NO"
        cf_note = f"Margin: {margin_txt} | {rev_txt}"
    elif cf is not None and cf.status == "FAILED_CONFIDENCE":
        cf_status, cf_color, cf_bg = "FAILED", "#F59E0B", "rgba(245, 158, 11, 0.15)"
        cf_note = "Unavailable (Review: YES)"
    else:
        cf_status, cf_color, cf_bg = "SKIPPED", "#64748B", "rgba(100, 116, 139, 0.15)"
        cf_note = "Skipped"

    # Stage 4: Screening Report
    if getattr(result, "workflow_status", "") == "REPORT_GENERATION_FAILED":
        r_status, r_color, r_bg = "FAILED", "#EF4444", "rgba(239, 68, 68, 0.15)"
        r_note = "File persistence failed"
    elif sr is not None and getattr(sr, "json_path", None):
        r_status, r_color, r_bg = "PERSISTED", "#10B981", "rgba(16, 185, 129, 0.15)"
        r_note = "JSON & Markdown saved"
    elif sr is not None:
        r_status, r_color, r_bg = "GENERATED", "#10B981", "rgba(16, 185, 129, 0.15)"
        r_note = "In-memory report ready"
    else:
        r_status, r_color, r_bg = "SKIPPED", "#64748B", "rgba(100, 116, 139, 0.15)"
        r_note = "Not synthesized"

    stages = [
        {"num": "1", "name": "Image Quality Agent", "role": "Quality Gatekeeper", "icon": "🔬", "status": q_status, "color": q_color, "bg": q_bg, "note": q_note},
        {"num": "2", "name": "DR Classification Agent", "role": "ViT-Tiny 5-Class", "icon": "🧠", "status": c_status, "color": c_color, "bg": c_bg, "note": c_note},
        {"num": "3", "name": "Confidence Agent", "role": "Uncertainty & Margin", "icon": "🎯", "status": cf_status, "color": cf_color, "bg": cf_bg, "note": cf_note},
        {"num": "4", "name": "Screening Report Agent", "role": "Audit Synthesis", "icon": "📋", "status": r_status, "color": r_color, "bg": r_bg, "note": r_note},
    ]

    st.markdown("##### 🔄 Multi-Agent Pipeline Sequential Execution")
    cols = st.columns(4)
    for col, stg in zip(cols, stages):
        with col:
            st.markdown(
                f"""
                <div style="background-color: #1E293B; border: 1px solid rgba(255, 255, 255, 0.08); border-top: 3px solid {stg['color']}; border-radius: 10px; padding: 0.85rem; height: 100%;">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                        <span style="font-size: 1.15rem;">{stg['icon']}</span>
                        <span style="background: {stg['bg']}; color: {stg['color']}; border: 1px solid {stg['color']}; padding: 2px 7px; border-radius: 9999px; font-size: 0.68rem; font-weight: 700; letter-spacing: 0.03em;">{stg['status']}</span>
                    </div>
                    <div style="font-weight: 600; color: #F8FAFC; font-size: 0.82rem; margin-bottom: 2px;">Stage {stg['num']}: {stg['name']}</div>
                    <div style="color: #94A3B8; font-size: 0.72rem; line-height: 1.3;">{stg['role']}</div>
                    <div style="color: {stg['color']}; font-size: 0.72rem; margin-top: 6px; font-weight: 500;">• {stg['note']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_tri_panel_explanation(
    original_image: Optional[Image.Image] = None,
    heatmap_path: Optional[str] = None,
    overlay_path: Optional[str] = None,
) -> None:
    """Renders side-by-side 3-panel comparative visualization: Original | Attention Rollout | Blended Overlay."""
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(
            """
            <div style="font-size: 0.82rem; font-weight: 600; color: #CBD5E1; margin-bottom: 6px; text-align: center;">
                1. Original Retinal Photograph
            </div>
            """,
            unsafe_allow_html=True,
        )
        if original_image is not None:
            st.image(original_image, use_container_width=True)
        else:
            st.markdown(
                """
                <div style="background: #0F172A; border: 1px dashed rgba(255,255,255,0.1); border-radius: 8px; height: 200px; display: flex; align-items: center; justify-content: center; color: #64748B; font-size: 0.8rem;">
                    Original Fundus Image Unavailable
                </div>
                """,
                unsafe_allow_html=True,
            )

    with col2:
        st.markdown(
            """
            <div style="font-size: 0.82rem; font-weight: 600; color: #CBD5E1; margin-bottom: 6px; text-align: center;">
                2. Attention Rollout Heatmap
            </div>
            """,
            unsafe_allow_html=True,
        )
        if heatmap_path and Path(heatmap_path).exists():
            try:
                h_img = Image.open(heatmap_path)
                st.image(h_img, use_container_width=True)
            except Exception as e:
                st.warning(f"Could not load heatmap: {e}")
        else:
            st.markdown(
                """
                <div style="background: #0F172A; border: 1px dashed rgba(255,255,255,0.1); border-radius: 8px; height: 200px; display: flex; align-items: center; justify-content: center; color: #64748B; font-size: 0.8rem;">
                    Attention Heatmap Unavailable on Disk
                </div>
                """,
                unsafe_allow_html=True,
            )

    with col3:
        st.markdown(
            """
            <div style="font-size: 0.82rem; font-weight: 600; color: #CBD5E1; margin-bottom: 6px; text-align: center;">
                3. Blended Retinal Overlay
            </div>
            """,
            unsafe_allow_html=True,
        )
        if overlay_path and Path(overlay_path).exists():
            try:
                o_img = Image.open(overlay_path)
                st.image(o_img, use_container_width=True)
            except Exception as e:
                st.warning(f"Could not load overlay: {e}")
        else:
            st.markdown(
                """
                <div style="background: #0F172A; border: 1px dashed rgba(255,255,255,0.1); border-radius: 8px; height: 200px; display: flex; align-items: center; justify-content: center; color: #64748B; font-size: 0.8rem;">
                    Blended Overlay Unavailable on Disk
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_screening_summary_dashboard(result: Any) -> None:
    """Renders the executive multi-agent screening summary dashboard."""
    qr = getattr(result, "quality_report", None)
    cr = getattr(result, "classification_report", None)
    cf = getattr(result, "confidence_report", None)
    sr = getattr(result, "screening_report", None)

    # Resolve sub-status labels
    q_label = qr.overall_status if qr else "SKIPPED"
    if cr and cr.status == "SUCCESS":
        c_label = f"Grade {cr.predicted_grade} ({cr.confidence:.1f}%)"
    elif cr and cr.status == "FAILED_CLASSIFICATION":
        c_label = "FAILED"
    elif cr and cr.status == "BLOCKED_BY_QUALITY":
        c_label = "BLOCKED"
    else:
        c_label = "SKIPPED"

    if cf and cf.status == "SUCCESS":
        rev_flag = "Review Required" if cf.requires_human_review else "No Review Flag"
        cf_label = f"{cf.confidence_status} ({rev_flag})"
    elif cf and cf.status == "FAILED_CONFIDENCE":
        cf_label = "UNAVAILABLE (Review)"
    elif cf and cf.status == "BLOCKED_BY_CLASSIFICATION":
        cf_label = "BLOCKED"
    else:
        cf_label = "SKIPPED"

    if getattr(result, "workflow_status", "") == "REPORT_GENERATION_FAILED":
        r_label = "PERSIST_FAIL"
    elif sr and getattr(sr, "json_path", None):
        r_label = "PERSISTED"
    elif sr:
        r_label = "GENERATED"
    else:
        r_label = "SKIPPED"

    st.markdown(
        f"""
        <div style="background-color: #1E293B; border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 12px; padding: 1.1rem; margin-bottom: 1.25rem;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; border-bottom: 1px solid rgba(255, 255, 255, 0.06); padding-bottom: 8px;">
                <div>
                    <span style="font-size: 0.85rem; color: #94A3B8; text-transform: uppercase; font-weight: 600; letter-spacing: 0.05em;">Screening Executive Summary</span>
                    <span style="margin-left: 10px; font-family: monospace; font-size: 0.8rem; color: #38BDF8;">Workflow: {result.workflow_id}</span>
                </div>
                {get_workflow_status_badge(result.workflow_status)}
            </div>
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 10px; font-size: 0.8rem;">
                <div style="background: #0F172A; padding: 8px 12px; border-radius: 8px; border: 1px solid rgba(255, 255, 255, 0.04);">
                    <div style="color: #94A3B8; font-size: 0.72rem; text-transform: uppercase;">Image Identifier</div>
                    <div style="color: #F8FAFC; font-weight: 600; font-family: monospace; font-size: 0.9rem; margin-top: 2px;">{result.image_id}</div>
                </div>
                <div style="background: #0F172A; padding: 8px 12px; border-radius: 8px; border: 1px solid rgba(255, 255, 255, 0.04);">
                    <div style="color: #94A3B8; font-size: 0.72rem; text-transform: uppercase;">Processing Duration</div>
                    <div style="color: #38BDF8; font-weight: 700; font-family: monospace; font-size: 0.9rem; margin-top: 2px;">{result.duration_seconds:.2f} s</div>
                </div>
                <div style="background: #0F172A; padding: 8px 12px; border-radius: 8px; border: 1px solid rgba(255, 255, 255, 0.04);">
                    <div style="color: #94A3B8; font-size: 0.72rem; text-transform: uppercase;">Quality Stage</div>
                    <div style="color: #F8FAFC; font-weight: 600; font-size: 0.9rem; margin-top: 2px;">{q_label}</div>
                </div>
                <div style="background: #0F172A; padding: 8px 12px; border-radius: 8px; border: 1px solid rgba(255, 255, 255, 0.04);">
                    <div style="color: #94A3B8; font-size: 0.72rem; text-transform: uppercase;">Classification Stage</div>
                    <div style="color: #F8FAFC; font-weight: 600; font-size: 0.85rem; margin-top: 2px;">{c_label}</div>
                </div>
                <div style="background: #0F172A; padding: 8px 12px; border-radius: 8px; border: 1px solid rgba(255, 255, 255, 0.04);">
                    <div style="color: #94A3B8; font-size: 0.72rem; text-transform: uppercase;">Confidence Stage</div>
                    <div style="color: #F8FAFC; font-weight: 600; font-size: 0.85rem; margin-top: 2px;">{cf_label}</div>
                </div>
                <div style="background: #0F172A; padding: 8px 12px; border-radius: 8px; border: 1px solid rgba(255, 255, 255, 0.04);">
                    <div style="color: #94A3B8; font-size: 0.72rem; text-transform: uppercase;">Report Generation</div>
                    <div style="color: #F8FAFC; font-weight: 600; font-size: 0.9rem; margin-top: 2px;">{r_label}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
