"""New Screening page: Retinal image intake, multi-agent execution, and results dashboard."""

import hashlib
import json
from pathlib import Path
from typing import Optional, Any
from PIL import Image
import streamlit as st

from frontend.components.header import render_header
from frontend.components.status_badge import (
    get_grade_badge,
    get_quality_badge,
    get_workflow_status_badge,
    get_confidence_badge,
    get_human_review_badge,
)
from frontend.components.visualizations import (
    render_image_preview_box,
    render_probability_bars,
    render_workflow_pipeline_stepper,
    render_screening_summary_dashboard,
)
from src.schemas.agent_schemas import (
    WorkflowResult,
    WorkflowStatus,
    OverallQualityStatus,
    ClassificationStatus,
    ConfidenceExecutionStatus,
    ConfidenceStatus,
)


@st.cache_resource
def _get_production_workflow_controller() -> Any:
    """Instantiates and caches the production WorkflowController and all four specialist agents.
    
    Uses @st.cache_resource to prevent re-instantiating the ViT model, loading weights,
    or re-initializing agents across Streamlit script reruns.
    """
    base_dir = Path("outputs/agentic/dashboard_screenings")
    reports_dir = base_dir / "screening_reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    from src.agents.image_quality_agent import ImageQualityAgent
    from src.agents.classification_agent import DRClassificationAgent
    from src.agents.confidence_agent import ConfidenceAgent
    from src.agents.screening_report_agent import ScreeningReportAgent
    from src.orchestration.workflow_controller import WorkflowController

    q_agent = ImageQualityAgent()
    c_agent = DRClassificationAgent()
    conf_agent = ConfidenceAgent()
    r_agent = ScreeningReportAgent(output_dir=reports_dir)

    return WorkflowController(
        quality_agent=q_agent,
        classification_agent=c_agent,
        confidence_agent=conf_agent,
        screening_report_agent=r_agent,
        output_dir=reports_dir,
    )


def get_workflow_controller(override_controller: Optional[Any] = None) -> Any:
    """Resolves the active WorkflowController: override arg > session_state override > cached production."""
    if override_controller is not None:
        return override_controller
    if "workflow_controller_override" in st.session_state and st.session_state["workflow_controller_override"] is not None:
        return st.session_state["workflow_controller_override"]
    return _get_production_workflow_controller()


def render_screening(controller: Optional[Any] = None) -> None:
    """Renders the New Screening patient intake and multi-agent analysis page."""
    render_header(subtitle="Patient Fundus Intake & Multi-Agent Screening")

    # =========================================================================
    # Section 1: Pre-Screening Guidelines & Header
    # =========================================================================
    st.markdown("### 📸 Retinal Photograph Upload")
    st.markdown(
        "<p style='color: #94A3B8; font-size: 0.9rem; margin-top: -8px;'>"
        "Upload a color retinal fundus photograph for multi-agent evaluation. "
        "Supported formats: <code>PNG</code>, <code>JPG</code>, <code>JPEG</code>, <code>TIFF</code>."
        "</p>",
        unsafe_allow_html=True,
    )

    # =========================================================================
    # Section 2: File Upload & Live Preview
    # =========================================================================
    col_upload, col_preview = st.columns([1.1, 0.9])
    
    uploaded_file = None
    uploaded_pil_image = None

    with col_upload:
        uploaded_file = st.file_uploader(
            label="Upload Retinal Fundus Photograph",
            type=["png", "jpg", "jpeg", "tif", "tiff"],
            help="Select a color fundus image (minimum recommended resolution: 640×480)",
            label_visibility="collapsed",
        )

        st.markdown(
            """
            <div style="background-color: #1E293B; border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 8px; padding: 0.85rem; font-size: 0.8rem; margin-top: 0.5rem; margin-bottom: 0.8rem;">
                <div style="color: #38BDF8; font-weight: 600; margin-bottom: 4px;">Intake Quality Standards:</div>
                <ul style="margin: 0; padding-left: 1.2rem; color: #94A3B8; line-height: 1.5;">
                    <li>Field of view: 45° to 50° non-mydriatic or mydriatic fundus scan.</li>
                    <li>Adequate illumination across retinal vessels and macula.</li>
                    <li>Absence of severe camera motion or lens condensation blur.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Patient Identifier input (optional)
        patient_id = st.text_input(
            label="Patient / Subject Identifier (Optional)",
            value="",
            placeholder="e.g. PATIENT_2026_001",
            help="Optional identifier attached to screening report and audit trail.",
        )

        # File change detection: clear previous result if a new/different image is uploaded
        if uploaded_file is not None:
            file_bytes = uploaded_file.getvalue()
            file_hash = hashlib.md5(file_bytes).hexdigest()
            if st.session_state.get("active_file_hash") != file_hash:
                st.session_state["active_file_hash"] = file_hash
                st.session_state["screening_result"] = None
                st.session_state["active_image_id"] = None
                try:
                    uploaded_pil_image = Image.open(uploaded_file).convert("RGB")
                    st.session_state["active_uploaded_image"] = uploaded_pil_image
                    st.session_state["upload_decode_error"] = None
                except Exception as e:
                    st.session_state["active_uploaded_image"] = None
                    st.session_state["upload_decode_error"] = str(e)
            else:
                uploaded_pil_image = st.session_state.get("active_uploaded_image")
        else:
            # Preserve existing active uploaded image across page navigation
            uploaded_pil_image = st.session_state.get("active_uploaded_image")

        btn_col1, btn_col2 = st.columns([1.5, 1])
        with btn_col1:
            run_btn = st.button(
                "🚀 Execute Multi-Agent Screening",
                type="primary",
                use_container_width=True,
                disabled=uploaded_file is None or st.session_state.get("upload_decode_error") is not None,
            )
        with btn_col2:
            reset_btn = st.button(
                "🔄 Reset / Clear",
                use_container_width=True,
                disabled=uploaded_file is None and st.session_state.get("screening_result") is None,
            )
            if reset_btn:
                st.session_state["screening_result"] = None
                st.session_state["active_file_hash"] = None
                st.session_state["active_image_id"] = None
                st.session_state["active_uploaded_image"] = None
                st.session_state["upload_decode_error"] = None
                st.rerun()

    with col_preview:
        if st.session_state.get("upload_decode_error"):
            st.error(f"Failed to decode image file: {st.session_state['upload_decode_error']}")
        elif uploaded_pil_image is not None:
            caption_name = uploaded_file.name if uploaded_file is not None else "Active Retinal Photograph"
            try:
                render_image_preview_box(uploaded_pil_image, caption=f"Intake: {caption_name}")
            except Exception as e:
                st.error(f"Failed to render image preview: {e}")
        else:
            st.markdown(
                """
                <div style="background-color: #0F172A; border: 2px dashed rgba(255, 255, 255, 0.12); border-radius: 12px; height: 260px; display: flex; flex-direction: column; align-items: center; justify-content: center; text-align: center; padding: 1.5rem;">
                    <span style="font-size: 2.2rem; margin-bottom: 8px;">📷</span>
                    <div style="color: #CBD5E1; font-weight: 600; font-size: 0.95rem;">No Fundus Photograph Selected</div>
                    <div style="color: #64748B; font-size: 0.8rem; margin-top: 4px;">Upload a file using the intake selector on the left to preview dimensions and aspect ratio.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # =========================================================================
    # Section 3: Screening Workflow Execution
    # =========================================================================
    if run_btn and uploaded_file is not None:
        try:
            if uploaded_pil_image is None:
                uploaded_pil_image = Image.open(uploaded_file).convert("RGB")
                st.session_state["active_uploaded_image"] = uploaded_pil_image

            raw_id = patient_id.strip() if patient_id and patient_id.strip() else Path(uploaded_file.name).stem
            clean_id = "".join(c if c.isalnum() or c in "._-" else "_" for c in raw_id)

            with st.spinner("Executing Multi-Agent Screening Workflow (Quality ➔ ViT Classification ➔ Confidence ➔ Report)..."):
                ctrl = get_workflow_controller(controller)
                result: WorkflowResult = ctrl.run_screening(
                    image_input=uploaded_pil_image,
                    image_id=clean_id,
                    save_reports=True,
                )
                st.session_state["screening_result"] = result
                st.session_state["active_image_id"] = clean_id
        except Exception as e:
            st.error(f"Screening workflow execution failed: {e}")

    # =========================================================================
    # Section 4: Multi-Agent Screening Results Dashboard
    # =========================================================================
    result: Optional[WorkflowResult] = st.session_state.get("screening_result")
    if result is None:
        return

    active_image = st.session_state.get("active_uploaded_image")

    st.markdown("<div style='margin-top: 2rem;'></div>", unsafe_allow_html=True)
    st.markdown("---")

    # -------------------------------------------------------------------------
    # 4.1 Executive Screening Result Summary
    # -------------------------------------------------------------------------
    st.markdown("### 📊 Screening Diagnostic Dashboard")
    render_screening_summary_dashboard(result)

    # -------------------------------------------------------------------------
    # 4.2 Sequential Workflow Pipeline Stepper
    # -------------------------------------------------------------------------
    render_workflow_pipeline_stepper(result)
    st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)

    # -------------------------------------------------------------------------
    # 4.3 Stage 1: Quality Gatekeeper Assessment
    # -------------------------------------------------------------------------
    qr = result.quality_report
    st.markdown("#### 1. Image Quality Assessment")
    
    if qr is not None:
        q_col_img, q_col_metrics = st.columns([0.8, 1.2])

        with q_col_img:
            if active_image is not None:
                st.image(active_image, caption="Evaluated Retinal Photograph", use_container_width=True)
            else:
                st.markdown(
                    """
                    <div style="background: #0F172A; border: 1px dashed rgba(255,255,255,0.1); border-radius: 8px; height: 180px; display: flex; align-items: center; justify-content: center; color: #64748B; font-size: 0.8rem;">
                        Retinal Photograph Evaluated
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with q_col_metrics:
            m_cols = st.columns(3)
            with m_cols[0]:
                b_val = f"{qr.blur_variance:.2f}" if qr.blur_variance is not None else "N/A"
                st.markdown(
                    f"""
                    <div style="background-color: #1E293B; border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 10px; padding: 0.9rem; height: 100%;">
                        <div style="font-size: 0.72rem; color: #94A3B8; text-transform: uppercase;">Blur Variance (Laplacian)</div>
                        <div style="font-size: 1.3rem; font-weight: 700; color: #F8FAFC; font-family: monospace; margin: 4px 0;">{b_val}</div>
                        <div style="font-size: 0.78rem; color: #38BDF8;">Assessment: <strong>{qr.blur_status}</strong></div>
                        <div style="font-size: 0.7rem; color: #64748B; margin-top: 4px;">Ref: &gt;100 sharp, &lt;50 blur</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with m_cols[1]:
                i_val = f"{qr.mean_retinal_intensity:.2f}" if qr.mean_retinal_intensity is not None else "N/A"
                st.markdown(
                    f"""
                    <div style="background-color: #1E293B; border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 10px; padding: 0.9rem; height: 100%;">
                        <div style="font-size: 0.72rem; color: #94A3B8; text-transform: uppercase;">Mean Retinal Intensity</div>
                        <div style="font-size: 1.3rem; font-weight: 700; color: #F8FAFC; font-family: monospace; margin: 4px 0;">{i_val}</div>
                        <div style="font-size: 0.78rem; color: #38BDF8;">Assessment: <strong>{qr.exposure_status}</strong></div>
                        <div style="font-size: 0.7rem; color: #64748B; margin-top: 4px;">Normal range: [40, 180]</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with m_cols[2]:
                perm_color = "#10B981" if qr.continue_automated_grading else "#EF4444"
                perm_text = "PERMITTED" if qr.continue_automated_grading else "BLOCKED"
                st.markdown(
                    f"""
                    <div style="background-color: #1E293B; border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 10px; padding: 0.9rem; height: 100%;">
                        <div style="font-size: 0.72rem; color: #94A3B8; text-transform: uppercase;">Overall Decision</div>
                        <div style="margin: 6px 0;">{get_quality_badge(qr.overall_status)}</div>
                        <div style="font-size: 0.78rem; color: {perm_color}; font-weight: 600;">Grading: {perm_text}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            if qr.quality_warnings:
                st.markdown(
                    """
                    <div style="background: rgba(245, 158, 11, 0.08); border: 1px solid rgba(245, 158, 11, 0.25); border-radius: 8px; padding: 0.75rem 1rem; margin-top: 0.75rem;">
                        <strong style="color: #F59E0B; font-size: 0.85rem;">⚠️ Quality Gatekeeper Warnings:</strong>
                        <ul style="margin: 4px 0 0 0; padding-left: 1.2rem; color: #CBD5E1; font-size: 0.82rem;">
                    """
                    + "".join(f"<li>{w}</li>" for w in qr.quality_warnings)
                    + "</ul></div>",
                    unsafe_allow_html=True,
                )

            if qr.rejection_reason:
                st.markdown(
                    f"""
                    <div style="background: rgba(239, 68, 68, 0.1); border: 1px solid #EF4444; border-radius: 8px; padding: 0.75rem 1rem; margin-top: 0.75rem;">
                        <strong style="color: #EF4444; font-size: 0.85rem;">🛑 Automated Grading Rejection Reason:</strong>
                        <p style="margin: 4px 0 0 0; color: #FCA5A5; font-size: 0.85rem;">{qr.rejection_reason}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown(
                """
                <div style="background: rgba(56, 189, 248, 0.06); border: 1px solid rgba(56, 189, 248, 0.18); border-radius: 8px; padding: 0.65rem 0.9rem; margin-top: 0.75rem; font-size: 0.78rem; color: #94A3B8; line-height: 1.4;">
                    <strong style="color: #38BDF8;">ℹ️ Engineering Notice:</strong> These metrics represent automated image-processing checks (Laplacian variance and mean intensity) for technical usability, not clinical ophthalmic gradability.
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.info("Image Quality report is unavailable.")

    st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)

    # -------------------------------------------------------------------------
    # 4.4 Stage 2: ViT-Tiny DR Classification
    # -------------------------------------------------------------------------
    cr = result.classification_report
    st.markdown("#### 2. DR Classification (ViT-Tiny)")

    if cr is not None and cr.status == ClassificationStatus.SUCCESS.value:
        c_col1, c_col2 = st.columns([1, 1.2])
        with c_col1:
            grade_badge = get_grade_badge(cr.predicted_grade, cr.predicted_grade_label)
            conf_val = f"{cr.confidence:.2f}%" if cr.confidence is not None else "N/A"
            st.markdown(
                f"""
                <div style="background-color: #1E293B; border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 12px; padding: 1.2rem; height: 100%;">
                    <div style="color: #94A3B8; font-size: 0.75rem; text-transform: uppercase; font-weight: 600; letter-spacing: 0.05em; margin-bottom: 8px;">
                        Model-Predicted DR Grade
                    </div>
                    <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 12px;">
                        {grade_badge}
                    </div>
                    <div style="margin-top: 12px;">
                        <span style="color: #94A3B8; font-size: 0.8rem;">Softmax Confidence:</span>
                        <span style="color: #38BDF8; font-size: 1.35rem; font-weight: 700; font-family: monospace; margin-left: 8px;">{conf_val}</span>
                    </div>
                    <div style="background: rgba(245, 158, 11, 0.08); border-left: 3px solid #F59E0B; border-radius: 6px; padding: 0.7rem 0.9rem; margin-top: 1rem; font-size: 0.8rem; color: #CBD5E1; line-height: 1.45;">
                        <strong style="color: #F59E0B;">⚠️ Clinical Disclaimer:</strong> Model confidence is an uncalibrated softmax score and should not be interpreted as clinical certainty or a confirmed diagnosis.
                    </div>
                    <div style="margin-top: 12px; font-size: 0.75rem; color: #64748B; font-family: monospace;">
                        Architecture: {cr.model_name}<br>
                        Execution Device: {cr.device.upper()}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c_col2:
            st.markdown(
                """
                <div style="background-color: #1E293B; border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 12px; padding: 1.2rem; height: 100%;">
                """,
                unsafe_allow_html=True,
            )
            render_probability_bars(cr.class_probabilities)
            st.markdown("</div>", unsafe_allow_html=True)

    elif cr is not None and cr.status == ClassificationStatus.BLOCKED_BY_QUALITY.value:
        st.markdown(
            """
            <div style="background-color: #1E293B; border: 1px dashed rgba(239, 68, 68, 0.3); border-radius: 10px; padding: 1rem 1.2rem; color: #CBD5E1; font-size: 0.88rem;">
                <span style="color: #EF4444; font-weight: 600;">🚫 DR Classification Halted:</span>
                Downstream neural network inference was prevented because the retinal photograph did not meet quality gatekeeper standards.
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif cr is not None and cr.status == ClassificationStatus.FAILED_CLASSIFICATION.value:
        st.markdown(
            f"""
            <div style="background-color: #1E293B; border: 1px solid #EF4444; border-radius: 10px; padding: 1rem 1.2rem; color: #FCA5A5; font-size: 0.88rem;">
                <strong>Classification Agent Failure:</strong> {cr.error_message or 'Unknown model error'}
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.info("DR Classification was not executed for this image.")

    st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)

    # -------------------------------------------------------------------------
    # 4.5 Stage 3: Confidence Agent (Uncertainty & Human Review Gate)
    # -------------------------------------------------------------------------
    cf = getattr(result, "confidence_report", None)
    st.markdown("#### 3. Confidence Assessment & Human Review Gate")

    if cf is not None and cf.status == ConfidenceExecutionStatus.SUCCESS.value:
        cf_col1, cf_col2, cf_col3, cf_col4 = st.columns(4)
        max_p_str = f"{cf.confidence_score * 100:.2f}%" if cf.confidence_score is not None else "N/A"
        sec_p_str = f"{cf.second_highest_probability * 100:.2f}%" if cf.second_highest_probability is not None else "N/A"
        margin_str = f"{cf.confidence_margin * 100:.2f}%" if cf.confidence_margin is not None else "N/A"
        runner_up_str = (
            f"Grade {cf.second_highest_grade} ({cf.second_highest_grade_label})"
            if cf.second_highest_grade is not None
            else "Runner-Up Class"
        )

        with cf_col1:
            st.markdown(
                f"""
                <div style="background-color: #1E293B; border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 10px; padding: 0.9rem; height: 100%;">
                    <div style="font-size: 0.72rem; color: #94A3B8; text-transform: uppercase;">Max Softmax Confidence</div>
                    <div style="font-size: 1.35rem; font-weight: 700; color: #38BDF8; font-family: monospace; margin: 4px 0;">{max_p_str}</div>
                    <div style="font-size: 0.75rem; color: #94A3B8;">Predicted Grade {cf.predicted_grade}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with cf_col2:
            st.markdown(
                f"""
                <div style="background-color: #1E293B; border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 10px; padding: 0.9rem; height: 100%;">
                    <div style="font-size: 0.72rem; color: #94A3B8; text-transform: uppercase;">2nd Highest Probability</div>
                    <div style="font-size: 1.35rem; font-weight: 700; color: #CBD5E1; font-family: monospace; margin: 4px 0;">{sec_p_str}</div>
                    <div style="font-size: 0.75rem; color: #94A3B8;">{runner_up_str}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with cf_col3:
            st.markdown(
                f"""
                <div style="background-color: #1E293B; border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 10px; padding: 0.9rem; height: 100%;">
                    <div style="font-size: 0.72rem; color: #94A3B8; text-transform: uppercase;">Top-Two Margin</div>
                    <div style="font-size: 1.35rem; font-weight: 700; color: #2DD4BF; font-family: monospace; margin: 4px 0;">{margin_str}</div>
                    <div style="font-size: 0.75rem; color: #94A3B8;">p₁ − p₂ separation</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with cf_col4:
            st.markdown(
                f"""
                <div style="background-color: #1E293B; border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 10px; padding: 0.9rem; height: 100%;">
                    <div style="font-size: 0.72rem; color: #94A3B8; text-transform: uppercase;">Confidence &amp; Review</div>
                    <div style="margin: 6px 0;">{get_confidence_badge(cf.confidence_status)}</div>
                    <div style="margin-top: 6px;">{get_human_review_badge(cf.requires_human_review)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if cf.requires_human_review:
            st.markdown(
                f"""
                <div style="background: rgba(239, 68, 68, 0.1); border: 1px solid #EF4444; border-radius: 8px; padding: 0.8rem 1rem; margin-top: 0.85rem;">
                    <strong style="color: #EF4444; font-size: 0.88rem;">⚠️ Human Review Required ({cf.confidence_status} Confidence):</strong>
                    <p style="margin: 4px 0 0 0; color: #FECACA; font-size: 0.83rem;">{cf.review_reason or 'Uncertain prediction flagged for specialist review.'}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif cf.confidence_status == ConfidenceStatus.MODERATE.value:
            st.markdown(
                f"""
                <div style="background: rgba(245, 158, 11, 0.1); border: 1px solid #F59E0B; border-radius: 8px; padding: 0.8rem 1rem; margin-top: 0.85rem;">
                    <strong style="color: #F59E0B; font-size: 0.88rem;">⚠️ Moderate Confidence Uncertainty:</strong>
                    <p style="margin: 4px 0 0 0; color: #FDE68A; font-size: 0.83rem;">{cf.review_reason or 'Interpret prediction cautiously.'}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div style="background: rgba(16, 185, 129, 0.08); border: 1px solid rgba(16, 185, 129, 0.3); border-radius: 8px; padding: 0.8rem 1rem; margin-top: 0.85rem;">
                    <strong style="color: #10B981; font-size: 0.85rem;">✅ Provisional High Confidence Criteria Met:</strong>
                    <p style="margin: 4px 0 0 0; color: #CBD5E1; font-size: 0.82rem;">{cf.review_reason or 'Meets confidence and margin criteria.'}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(
            """
            <div style="background: rgba(56, 189, 248, 0.06); border-left: 3px solid #38BDF8; border-radius: 6px; padding: 0.7rem 0.9rem; margin-top: 0.75rem; font-size: 0.8rem; color: #CBD5E1; line-height: 1.45;">
                <strong style="color: #38BDF8;">ℹ️ Confidence Limitation:</strong> Softmax probabilities and top-two margins are uncalibrated model outputs using provisional validation thresholds. They do not guarantee prediction correctness, detect all errors, or generate clinical referral decisions.
            </div>
            """,
            unsafe_allow_html=True,
        )

    elif cf is not None and cf.status == ConfidenceExecutionStatus.BLOCKED_BY_CLASSIFICATION.value:
        st.markdown(
            """
            <div style="background-color: #1E293B; border: 1px dashed rgba(255, 255, 255, 0.1); border-radius: 10px; padding: 1rem 1.2rem; color: #94A3B8; font-size: 0.88rem;">
                <span>ℹ️ Confidence Evaluation Skipped:</span>
                Confidence assessment was blocked because upstream DR classification did not succeed or was rejected.
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif cf is not None and cf.status == ConfidenceExecutionStatus.FAILED_CONFIDENCE.value:
        st.markdown(
            f"""
            <div style="background-color: #1E293B; border: 1px solid #F59E0B; border-radius: 10px; padding: 1rem 1.2rem; color: #FCD34D; font-size: 0.88rem;">
                <strong>⚠️ Confidence Assessment Unavailable (Human Review Required):</strong> {cf.error_message or 'Confidence computation failed safely without assigning HIGH status.'}
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.info("Confidence assessment was not executed for this image.")

    st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)

    # -------------------------------------------------------------------------
    # 4.6 Stage 4: Screening Report & Export
    # -------------------------------------------------------------------------
    sr = result.screening_report
    st.markdown("#### 4. Screening Audit & Report Export")

    if result.workflow_status == WorkflowStatus.REPORT_GENERATION_FAILED.value:
        err_detail = result.error_message or (sr.error_message if sr else "Simulated disk write error")
        st.markdown(
            f"""
            <div style="background-color: rgba(239, 68, 68, 0.1); border: 1px solid #EF4444; border-radius: 8px; padding: 0.85rem 1rem; color: #FCA5A5; font-size: 0.85rem; margin-bottom: 1rem;">
                <strong style="color: #EF4444;">Screening Report Persistence Failure:</strong>
                Diagnostic grading succeeded, but saving the consolidated JSON or Markdown report to disk failed.
                <div style="margin-top: 4px; font-family: monospace; font-size: 0.8rem; color: #FECACA;">Error: {err_detail}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if sr is not None:
        json_content = ""
        md_content = ""

        # Retrieve or reconstruct report files
        if sr.json_path and Path(sr.json_path).exists():
            try:
                with open(sr.json_path, "r", encoding="utf-8") as f:
                    json_content = f.read()
            except Exception:
                json_content = json.dumps(sr.to_dict(), indent=2)
        else:
            json_content = json.dumps(sr.to_dict(), indent=2)

        if sr.markdown_path and Path(sr.markdown_path).exists():
            try:
                with open(sr.markdown_path, "r", encoding="utf-8") as f:
                    md_content = f.read()
            except Exception:
                md_content = f"# Screening Report {sr.report_id}\n\nStatus: {sr.overall_status}"
        else:
            md_content = f"# Screening Report {sr.report_id}\n\nStatus: {sr.overall_status}"

        # Status badge for report persistence
        persist_badge = "PERSISTED" if (sr.json_path and Path(sr.json_path).exists()) else ("FAILED" if result.workflow_status == WorkflowStatus.REPORT_GENERATION_FAILED.value else "IN-MEMORY")
        badge_color = "#10B981" if persist_badge == "PERSISTED" else ("#EF4444" if persist_badge == "FAILED" else "#F59E0B")
        badge_bg = "rgba(16, 185, 129, 0.12)" if persist_badge == "PERSISTED" else ("rgba(239, 68, 68, 0.12)" if persist_badge == "FAILED" else "rgba(245, 158, 11, 0.12)")

        st.markdown(
            f"""
            <div style="display: flex; justify-content: space-between; align-items: center; background: #0F172A; padding: 0.6rem 1rem; border-radius: 8px; border: 1px solid rgba(255, 255, 255, 0.05); margin-bottom: 0.8rem; font-size: 0.8rem;">
                <span style="color: #94A3B8;">Report Identifier: <code style="color: #38BDF8;">{sr.report_id}</code></span>
                <span style="background: {badge_bg}; color: {badge_color}; border: 1px solid {badge_color}; padding: 2px 8px; border-radius: 9999px; font-weight: 600; font-size: 0.72rem;">STATUS: {persist_badge}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        down_col1, down_col2 = st.columns([1, 1])
        with down_col1:
            st.download_button(
                label="📥 Download JSON Audit Ledger",
                data=json_content,
                file_name=f"{result.image_id}_{sr.report_id}.json",
                mime="application/json",
                use_container_width=True,
            )
        with down_col2:
            st.download_button(
                label="📥 Download Markdown Clinical Report",
                data=md_content,
                file_name=f"{result.image_id}_{sr.report_id}.md",
                mime="text/markdown",
                use_container_width=True,
            )

        with st.expander("📄 View Rendered Markdown Screening Report", expanded=False):
            st.markdown(md_content)

    elif result.workflow_status != WorkflowStatus.REPORT_GENERATION_FAILED.value:
        st.info("Screening report was not generated.")

    # -------------------------------------------------------------------------
    # 4.7 Complete Workflow Execution Trace (Audit Trail)
    # -------------------------------------------------------------------------
    with st.expander("🔍 Complete Multi-Agent Workflow Execution Trace", expanded=False):
        st.code(result.get_trace_text(), language="text")
        st.markdown(
            f"""
            <div style="font-size: 0.8rem; color: #94A3B8; margin-top: 8px;">
                <strong>Executed Agents:</strong> <code>{', '.join(result.executed_agents) if result.executed_agents else 'None'}</code><br>
                <strong>Duration:</strong> <code>{result.duration_seconds:.4f} seconds</code>
            </div>
            """,
            unsafe_allow_html=True,
        )
