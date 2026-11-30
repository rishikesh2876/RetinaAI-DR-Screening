"""Screening History and Report Management page.

Provides audit logging, search, filtering, and report inspection for
actual persisted screening records, maintaining strict separation between
live dashboard screenings and earlier smoke-test integration demonstrations.
"""

from datetime import datetime, date
import json
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from PIL import Image
import pandas as pd
import streamlit as st

from frontend.components.header import render_header
from frontend.components.status_badge import (
    get_grade_badge,
    get_quality_badge,
    get_workflow_status_badge,
    get_confidence_badge,
    get_human_review_badge,
)
from frontend.components.visualizations import render_probability_bars
from src.utils.logger import get_logger

logger = get_logger("ScreeningHistory")


def parse_screening_record(json_path: Path) -> Optional[Dict[str, Any]]:
    """Safely parses a single screening report JSON file into a standardized record.
    
    Returns None if the JSON file is invalid or corrupted, without raising an exception.
    """
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        logger.warning(f"Failed to read or parse JSON report {json_path}: {e}")
        return None

    if not isinstance(data, dict):
        return None

    rep_id = data.get("report_id") or json_path.stem
    img_id = data.get("image_id", "Unknown")
    
    # Extract patient identifier if present (do not fabricate)
    patient_id = data.get("patient_id")
    if not patient_id and str(img_id).startswith("PATIENT"):
        patient_id = str(img_id)

    created_at = data.get("created_at", "")
    ov_status = data.get("overall_status") or data.get("screening_status", "UNKNOWN")

    q_res = data.get("quality_assessment") or {}
    c_res = data.get("classification_result") or data.get("classification") or {}
    cf_res = data.get("confidence_result") or data.get("confidence_assessment") or {}
    x_res = data.get("explainability_result") or data.get("explanation") or {}

    # Check corresponding markdown report file on disk
    md_path = json_path.parent.parent / "markdown" / f"{json_path.stem}.md"
    if not md_path.exists():
        md_path = json_path.with_suffix(".md")
    md_exists = md_path.exists()

    pred_grade = c_res.get("predicted_grade")
    conf = c_res.get("confidence")
    if conf is not None:
        try:
            conf = round(float(conf), 2)
        except Exception:
            pass

    return {
        "report_id": rep_id,
        "image_id": img_id,
        "patient_id": patient_id,
        "created_at": created_at,
        "screening_timestamp": created_at[:19].replace("T", " ") if created_at else "Unknown",
        "overall_status": ov_status,
        "quality_status": q_res.get("overall_status", "N/A"),
        "quality_assessment": q_res,
        "predicted_grade": pred_grade,
        "grade_label": c_res.get("predicted_grade_label", "N/A"),
        "confidence": conf,
        "confidence_status": cf_res.get("confidence_status", "N/A"),
        "requires_human_review": cf_res.get("requires_human_review"),
        "confidence_margin": cf_res.get("confidence_margin"),
        "second_highest_probability": cf_res.get("second_highest_probability"),
        "review_reason": cf_res.get("review_reason"),
        "classification_result": c_res,
        "confidence_result": cf_res,
        "explainability_result": x_res,
        "warnings": data.get("warnings", []),
        "limitations": data.get("limitations", []),
        "json_path": str(json_path),
        "markdown_path": str(md_path) if md_exists else None,
        "json_persisted": True,
        "markdown_persisted": md_exists,
        "raw_data": data,
    }


def load_screening_records(
    category: str = "dashboard",
    directory_override: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Loads and parses screening records from disk for a specific category.
    
    Maintains strict separation between:
    - 'dashboard': outputs/agentic/dashboard_screenings/screening_reports/json
    - 'smoke_test': outputs/agentic/smoke_test/screening_reports/json
    """
    if directory_override is not None:
        r_dir = Path(directory_override)
    elif category == "smoke_test":
        r_dir = Path("outputs/agentic/smoke_test/screening_reports/json")
    else:
        r_dir = Path("outputs/agentic/dashboard_screenings/screening_reports/json")

    if not r_dir.exists() or not r_dir.is_dir():
        return []

    records = []
    seen_report_ids = set()

    for json_file in sorted(r_dir.glob("*.json"), reverse=True):
        if json_file.name == "report_metadata.json":
            continue
        
        record = parse_screening_record(json_file)
        if record is None:
            continue

        rep_id = record["report_id"]
        # Ensure duplicate filenames with distinct screening IDs are preserved
        if rep_id in seen_report_ids:
            continue
        seen_report_ids.add(rep_id)
        records.append(record)

    # Sort descending by creation timestamp
    records.sort(key=lambda r: r.get("created_at", ""), reverse=True)
    return records


def _load_real_screening_records(directory_override: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Backward compatibility alias for load_screening_records."""
    return load_screening_records(category="dashboard", directory_override=directory_override)


def filter_screening_records(
    records: List[Dict[str, Any]],
    search_query: str = "",
    grade_filter: str = "All",
    quality_filter: str = "All",
    workflow_filter: str = "All",
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
) -> List[Dict[str, Any]]:
    """Filters records based on search query, grade, quality, workflow status, and date range."""
    filtered = []
    query = search_query.strip().lower()

    for r in records:
        # 1. Search Query (Image ID, Patient ID, or Report ID)
        if query:
            img_id = str(r.get("image_id", "")).lower()
            pat_id = str(r.get("patient_id", "")).lower()
            rep_id = str(r.get("report_id", "")).lower()
            if query not in img_id and query not in pat_id and query not in rep_id:
                continue

        # 2. Predicted Grade Filter
        if grade_filter != "All":
            pg = r.get("predicted_grade")
            if grade_filter == "Not Graded":
                if pg is not None:
                    continue
            else:
                try:
                    # Match by numeric index prefix (e.g. "Grade 2" or "2")
                    target_grade = int(grade_filter.split(":")[0].replace("Grade", "").strip())
                    if pg != target_grade:
                        continue
                except Exception:
                    pass

        # 3. Quality Status Filter
        if quality_filter != "All":
            qs = str(r.get("quality_status", "")).upper()
            if qs != quality_filter.upper():
                continue

        # 4. Workflow Status Filter
        if workflow_filter != "All":
            ws = str(r.get("overall_status", "")).upper()
            if ws != workflow_filter.upper():
                continue

        # 5. Date Range Filter
        if start_date is not None or end_date is not None:
            cat = r.get("created_at", "")
            if cat:
                try:
                    rec_date = datetime.fromisoformat(cat).date()
                    if start_date is not None and rec_date < start_date:
                        continue
                    if end_date is not None and rec_date > end_date:
                        continue
                except Exception:
                    pass

        filtered.append(r)

    return filtered


def render_history(
    dashboard_dir_override: Optional[Path] = None,
    smoke_test_dir_override: Optional[Path] = None,
) -> None:
    """Renders the historical screening log, search/filter controls, and detail audit view."""
    render_header(subtitle="Historical Screening Records & Audit Logs")

    # =========================================================================
    # Section 1: Record Category Selection (Separation of Concerns)
    # =========================================================================
    # Check session state overrides for testing
    d_override = dashboard_dir_override or st.session_state.get("history_dashboard_dir_override")
    s_override = smoke_test_dir_override or st.session_state.get("history_smoke_test_dir_override")

    st.markdown("### 📋 Screening Audit Records")

    category = st.radio(
        label="Select Record Source:",
        options=["🖥️ Live Dashboard Screenings", "🧪 Integration Smoke-Test Demonstrations (Milestone 7.6)"],
        index=0,
        horizontal=True,
        label_visibility="collapsed",
    )

    is_smoke_test = "Smoke-Test" in category
    current_category = "smoke_test" if is_smoke_test else "dashboard"

    if is_smoke_test:
        st.markdown(
            """
            <div style="background-color: rgba(245, 158, 11, 0.08); border-left: 4px solid #F59E0B; border-radius: 8px; padding: 0.9rem 1.1rem; margin-top: 0.8rem; margin-bottom: 1.2rem;">
                <div style="display: flex; align-items: center; gap: 8px;">
                    <span style="font-size: 1.15rem;">🧪</span>
                    <strong style="color: #F59E0B; font-size: 0.92rem;">Demonstration Record Notice (Milestone 7.6)</strong>
                </div>
                <p style="margin: 4px 0 0 0; color: #CBD5E1; font-size: 0.84rem; line-height: 1.45;">
                    These 13 integration records were generated during the Milestone 7.6 end-to-end integration smoke test to verify 
                    central controller orchestration, agent handoffs, and failure propagation. They represent 
                    <strong>engineering verification runs</strong>, not clinical patient records or external evaluation samples.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<p style='color: #94A3B8; font-size: 0.88rem; margin-top: -4px; margin-bottom: 1rem;'>"
            "Displays screening records generated through the RetinaAI dashboard and serialized to disk."
            "</p>",
            unsafe_allow_html=True,
        )

    # Load actual records from selected category
    dir_to_use = s_override if is_smoke_test else d_override
    records = load_screening_records(category=current_category, directory_override=dir_to_use)

    # =========================================================================
    # Section 2: Empty State Handling
    # =========================================================================
    if not records:
        empty_msg = (
            "No live dashboard screening records have been saved yet. "
            "Upload and screen retinal photographs on the **New Screening** page to generate audit logs here."
            if not is_smoke_test
            else "No smoke-test records found in <code>outputs/agentic/smoke_test/screening_reports/json</code>."
        )
        st.markdown(
            f"""
            <div style="background-color: #0F172A; border: 1px dashed rgba(255, 255, 255, 0.12); border-radius: 12px; padding: 3rem 1.5rem; text-align: center; margin-top: 1rem;">
                <span style="font-size: 2.8rem; display: block; margin-bottom: 12px;">📁</span>
                <div style="color: #F8FAFC; font-weight: 600; font-size: 1.1rem; margin-bottom: 6px;">No Screening Records Found</div>
                <div style="color: #94A3B8; font-size: 0.85rem; max-width: 500px; margin: 0 auto; line-height: 1.5;">
                    {empty_msg}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    # =========================================================================
    # Section 3: Search and Filtering Controls
    # =========================================================================
    with st.expander("🔍 Search and Filter Screening Records", expanded=True):
        search_col1, search_col2 = st.columns([2, 1])
        with search_col1:
            search_query = st.text_input(
                "Search by Image ID, Patient ID, or Report ID:",
                value=st.session_state.get("history_search_query", ""),
                placeholder="e.g. 005b95c28852 or PATIENT_001",
                key="history_search_input",
            )
        with search_col2:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            if st.button("🔄 Clear Filters", use_container_width=True):
                st.session_state["history_search_query"] = ""
                st.session_state["history_grade_filter"] = "All"
                st.session_state["history_quality_filter"] = "All"
                st.session_state["history_workflow_filter"] = "All"
                st.session_state["history_start_date"] = None
                st.session_state["history_end_date"] = None
                st.rerun()

        f_col1, f_col2, f_col3, f_col4 = st.columns(4)
        with f_col1:
            grade_options = [
                "All",
                "Grade 0: No DR",
                "Grade 1: Mild NPDR",
                "Grade 2: Moderate NPDR",
                "Grade 3: Severe NPDR",
                "Grade 4: Proliferative DR",
                "Not Graded",
            ]
            grade_filter = st.selectbox(
                "Predicted DR Grade:",
                options=grade_options,
                index=grade_options.index(st.session_state.get("history_grade_filter", "All")),
                key="history_grade_select",
            )
        with f_col2:
            quality_options = ["All", "PASS", "BORDERLINE", "REJECT", "N/A"]
            quality_filter = st.selectbox(
                "Quality Status:",
                options=quality_options,
                index=quality_options.index(st.session_state.get("history_quality_filter", "All")),
                key="history_quality_select",
            )
        with f_col3:
            workflow_options = [
                "All",
                "SCREENING_COMPLETED",
                "SCREENING_COMPLETED_WITH_WARNINGS",
                "IMAGE_REJECTED",
                "CLASSIFICATION_FAILED",
                "CLASSIFICATION_COMPLETED_CONFIDENCE_UNAVAILABLE",
                "CLASSIFICATION_COMPLETED_EXPLANATION_UNAVAILABLE",
                "SCREENING_FAILED",
                "SUCCESS",
                "SUCCESS_WITH_WARNINGS",
                "PARTIAL_SUCCESS",
                "REPORT_GENERATION_FAILED",
                "WORKFLOW_FAILED",
            ]
            # Deduplicate while preserving order
            workflow_options = list(dict.fromkeys(workflow_options))
            workflow_filter = st.selectbox(
                "Workflow Status:",
                options=workflow_options,
                index=workflow_options.index(st.session_state.get("history_workflow_filter", "All")),
                key="history_workflow_select",
            )
        with f_col4:
            d_val = st.date_input(
                "Date Range Filter:",
                value=[],
                help="Select start and end dates to filter screening timestamps.",
                key="history_date_range",
            )

    start_date = None
    end_date = None
    if isinstance(d_val, (list, tuple)) and len(d_val) == 2:
        start_date, end_date = d_val
    elif isinstance(d_val, (list, tuple)) and len(d_val) == 1:
        start_date = d_val[0]

    filtered_records = filter_screening_records(
        records=records,
        search_query=search_query,
        grade_filter=grade_filter,
        quality_filter=quality_filter,
        workflow_filter=workflow_filter,
        start_date=start_date,
        end_date=end_date,
    )

    # Summary metric pill
    st.markdown(
        f"""
        <div style="display: flex; gap: 15px; margin-top: 0.8rem; margin-bottom: 1.2rem; flex-wrap: wrap;">
            <div style="background: #1E293B; padding: 8px 14px; border-radius: 8px; border: 1px solid rgba(255, 255, 255, 0.06); font-size: 0.82rem;">
                <span style="color: #94A3B8;">Matching Records:</span> <strong style="color: #38BDF8;">{len(filtered_records)}</strong> of {len(records)}
            </div>
            <div style="background: #1E293B; padding: 8px 14px; border-radius: 8px; border: 1px solid rgba(255, 255, 255, 0.06); font-size: 0.82rem;">
                <span style="color: #94A3B8;">Storage Path:</span> <code style="color: #CBD5E1; font-size: 0.78rem;">{dir_to_use}</code>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not filtered_records:
        st.info("No screening records matched the active search and filter criteria.")
        return

    # =========================================================================
    # Section 4: Screening History Table
    # =========================================================================
    table_rows = []
    for r in filtered_records:
        rev_val = r.get("requires_human_review")
        rev_str = "REQUIRED" if rev_val is True else ("NO" if rev_val is False else "N/A")
        table_rows.append({
            "Screening ID": r["report_id"],
            "Image ID": r["image_id"],
            "Patient ID": r["patient_id"] or "—",
            "Screening Date/Time": r["screening_timestamp"],
            "Quality Status": r["quality_status"],
            "Predicted Grade": f"Grade {r['predicted_grade']}" if r["predicted_grade"] is not None else "Not Graded",
            "Grade Label": r["grade_label"],
            "Confidence (%)": f"{r['confidence']:.2f}%" if r["confidence"] is not None else "N/A",
            "Confidence Status": r.get("confidence_status", "N/A"),
            "Human Review": rev_str,
            "Workflow Status": r["overall_status"],
            "Report Persisted": "PERSISTED" if r["json_persisted"] else "MISSING",
        })

    df = pd.DataFrame(table_rows)
    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
    )

    # =========================================================================
    # Section 5: Screening Detail View
    # =========================================================================
    st.markdown("<div style='margin-top: 2rem;'></div>", unsafe_allow_html=True)
    st.markdown("### 🔬 Inspect Screening Record Details")

    record_map = {
        r["report_id"]: {
            "label": f"{r['image_id']} — {r['report_id']} ({r['screening_timestamp']})",
            "record": r,
        }
        for r in filtered_records
    }

    selected_rep_id = st.selectbox(
        "Select a screening record to inspect complete audit details:",
        options=list(record_map.keys()),
        format_func=lambda x: record_map[x]["label"],
        key="history_selected_report_id",
    )

    if not selected_rep_id or selected_rep_id not in record_map:
        return

    sel = record_map[selected_rep_id]["record"]
    q_data = sel.get("quality_assessment") or {}
    c_data = sel.get("classification_result") or {}
    cf_data = sel.get("confidence_result") or {}

    # 5.1 Overview Banner
    st.markdown(
        f"""
        <div style="background-color: #1E293B; border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 12px; padding: 1.1rem; margin-top: 1rem; margin-bottom: 1.5rem;">
            <div style="display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid rgba(255, 255, 255, 0.06); padding-bottom: 8px; margin-bottom: 10px;">
                <span style="font-size: 1rem; font-weight: 700; color: #F8FAFC;">Screening Audit: <code>{sel['report_id']}</code></span>
                {get_workflow_status_badge(sel['overall_status'])}
            </div>
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 10px; font-size: 0.82rem;">
                <div><span style="color: #94A3B8;">Image ID:</span> <strong style="color: #F8FAFC; font-family: monospace;">{sel['image_id']}</strong></div>
                <div><span style="color: #94A3B8;">Patient ID:</span> <strong style="color: #38BDF8; font-family: monospace;">{sel['patient_id'] or 'Not Specified'}</strong></div>
                <div><span style="color: #94A3B8;">Screening Date:</span> <strong style="color: #CBD5E1; font-family: monospace;">{sel['screening_timestamp']}</strong></div>
                <div><span style="color: #94A3B8;">Quality Decision:</span> {get_quality_badge(sel['quality_status'])}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 5.2 Quality Assessment Section
    st.markdown("#### 1. Image Quality Assessment")
    q_cols = st.columns(3)
    with q_cols[0]:
        bv = q_data.get("blur_variance")
        b_str = f"{bv:.2f}" if isinstance(bv, (int, float)) else "N/A"
        st.markdown(
            f"""
            <div style="background-color: #1E293B; border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 10px; padding: 0.85rem; height: 100%;">
                <div style="font-size: 0.72rem; color: #94A3B8; text-transform: uppercase;">Blur Variance (Laplacian)</div>
                <div style="font-size: 1.3rem; font-weight: 700; color: #F8FAFC; font-family: monospace; margin: 4px 0;">{b_str}</div>
                <div style="font-size: 0.78rem; color: #38BDF8;">Assessment: <strong>{q_data.get('blur_status', 'N/A')}</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with q_cols[1]:
        mi = q_data.get("mean_retinal_intensity")
        i_str = f"{mi:.2f}" if isinstance(mi, (int, float)) else "N/A"
        st.markdown(
            f"""
            <div style="background-color: #1E293B; border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 10px; padding: 0.85rem; height: 100%;">
                <div style="font-size: 0.72rem; color: #94A3B8; text-transform: uppercase;">Mean Retinal Intensity</div>
                <div style="font-size: 1.3rem; font-weight: 700; color: #F8FAFC; font-family: monospace; margin: 4px 0;">{i_str}</div>
                <div style="font-size: 0.78rem; color: #38BDF8;">Assessment: <strong>{q_data.get('exposure_status', 'N/A')}</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with q_cols[2]:
        can_grade = q_data.get("continue_automated_grading", False)
        perm_text = "PERMITTED" if can_grade else "BLOCKED"
        perm_color = "#10B981" if can_grade else "#EF4444"
        st.markdown(
            f"""
            <div style="background-color: #1E293B; border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 10px; padding: 0.85rem; height: 100%;">
                <div style="font-size: 0.72rem; color: #94A3B8; text-transform: uppercase;">Grading Decision</div>
                <div style="margin: 6px 0;">{get_quality_badge(q_data.get('overall_status'))}</div>
                <div style="font-size: 0.78rem; color: {perm_color}; font-weight: 600;">Status: {perm_text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if q_data.get("quality_warnings"):
        st.markdown(
            """
            <div style="background: rgba(245, 158, 11, 0.08); border: 1px solid rgba(245, 158, 11, 0.25); border-radius: 8px; padding: 0.75rem 1rem; margin-top: 0.75rem;">
                <strong style="color: #F59E0B; font-size: 0.85rem;">⚠️ Quality Gatekeeper Warnings:</strong>
                <ul style="margin: 4px 0 0 0; padding-left: 1.2rem; color: #CBD5E1; font-size: 0.82rem;">
            """
            + "".join(f"<li>{w}</li>" for w in q_data["quality_warnings"])
            + "</ul></div>",
            unsafe_allow_html=True,
        )

    if q_data.get("rejection_reason"):
        st.markdown(
            f"""
            <div style="background: rgba(239, 68, 68, 0.1); border: 1px solid #EF4444; border-radius: 8px; padding: 0.75rem 1rem; margin-top: 0.75rem;">
                <strong style="color: #EF4444; font-size: 0.85rem;">🛑 Automated Grading Rejection Reason:</strong>
                <p style="margin: 4px 0 0 0; color: #FCA5A5; font-size: 0.85rem;">{q_data['rejection_reason']}</p>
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

    # 5.3 DR Classification Section
    st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)
    st.markdown("#### 2. DR Classification (ViT-Tiny)")

    if sel["predicted_grade"] is not None and c_data.get("status") == "SUCCESS":
        c_col1, c_col2 = st.columns([1, 1.2])
        with c_col1:
            grade_badge = get_grade_badge(sel["predicted_grade"], sel["grade_label"])
            conf_val = f"{sel['confidence']:.2f}%" if sel["confidence"] is not None else "N/A"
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
                        Architecture: {c_data.get('model_name', 'vit_tiny_patch16_224')}<br>
                        Execution Device: {str(c_data.get('device', 'cpu')).upper()}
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
            render_probability_bars(c_data.get("class_probabilities", {}))
            st.markdown("</div>", unsafe_allow_html=True)
    elif c_data.get("status") == "BLOCKED_BY_QUALITY":
        st.markdown(
            """
            <div style="background-color: #1E293B; border: 1px dashed rgba(239, 68, 68, 0.3); border-radius: 10px; padding: 1rem 1.2rem; color: #CBD5E1; font-size: 0.88rem;">
                <span style="color: #EF4444; font-weight: 600;">🚫 DR Classification Halted:</span>
                Downstream neural network inference was prevented because image quality did not meet gatekeeper standards.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.info("DR Classification results are unavailable for this record.")

    # 5.4 Confidence Assessment Section
    st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)
    st.markdown("#### 3. Confidence Assessment & Human Review Gate")

    cf_exec_status = cf_data.get("status")
    if cf_exec_status == "SUCCESS":
        cf_cols = st.columns(4)
        c_score = cf_data.get("confidence_score")
        c_sec = cf_data.get("second_highest_probability")
        c_margin = cf_data.get("confidence_margin")
        c_tier = cf_data.get("confidence_status", "UNAVAILABLE")
        c_review = cf_data.get("requires_human_review")
        c_reason = cf_data.get("review_reason")
        sec_grade = cf_data.get("second_highest_grade")
        sec_label = cf_data.get("second_highest_grade_label")

        max_str = f"{float(c_score) * 100:.2f}%" if isinstance(c_score, (int, float)) else "N/A"
        sec_str = f"{float(c_sec) * 100:.2f}%" if isinstance(c_sec, (int, float)) else "N/A"
        margin_str = f"{float(c_margin) * 100:.2f}%" if isinstance(c_margin, (int, float)) else "N/A"
        runner_txt = f"Grade {sec_grade} ({sec_label})" if sec_grade is not None else "Runner-Up Class"

        with cf_cols[0]:
            st.markdown(
                f"""
                <div style="background-color: #1E293B; border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 10px; padding: 0.85rem; height: 100%;">
                    <div style="font-size: 0.72rem; color: #94A3B8; text-transform: uppercase;">Max Softmax Score</div>
                    <div style="font-size: 1.3rem; font-weight: 700; color: #38BDF8; font-family: monospace; margin: 4px 0;">{max_str}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with cf_cols[1]:
            st.markdown(
                f"""
                <div style="background-color: #1E293B; border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 10px; padding: 0.85rem; height: 100%;">
                    <div style="font-size: 0.72rem; color: #94A3B8; text-transform: uppercase;">2nd Highest Prob</div>
                    <div style="font-size: 1.3rem; font-weight: 700; color: #CBD5E1; font-family: monospace; margin: 4px 0;">{sec_str}</div>
                    <div style="font-size: 0.75rem; color: #94A3B8;">{runner_txt}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with cf_cols[2]:
            st.markdown(
                f"""
                <div style="background-color: #1E293B; border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 10px; padding: 0.85rem; height: 100%;">
                    <div style="font-size: 0.72rem; color: #94A3B8; text-transform: uppercase;">Top-Two Margin</div>
                    <div style="font-size: 1.3rem; font-weight: 700; color: #2DD4BF; font-family: monospace; margin: 4px 0;">{margin_str}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with cf_cols[3]:
            st.markdown(
                f"""
                <div style="background-color: #1E293B; border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 10px; padding: 0.85rem; height: 100%;">
                    <div style="font-size: 0.72rem; color: #94A3B8; text-transform: uppercase;">Confidence &amp; Review</div>
                    <div style="margin: 6px 0;">{get_confidence_badge(c_tier)}</div>
                    <div style="margin-top: 6px;">{get_human_review_badge(c_review)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if c_reason:
            border_c = "#EF4444" if c_review else ("#F59E0B" if c_tier == "MODERATE" else "#10B981")
            bg_c = "rgba(239, 68, 68, 0.08)" if c_review else ("rgba(245, 158, 11, 0.08)" if c_tier == "MODERATE" else "rgba(16, 185, 129, 0.08)")
            st.markdown(
                f"""
                <div style="background: {bg_c}; border-left: 3px solid {border_c}; border-radius: 6px; padding: 0.75rem 0.95rem; margin-top: 0.8rem; font-size: 0.82rem; color: #CBD5E1; line-height: 1.45;">
                    <strong>Assessment Rationale:</strong> {c_reason}
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(
            """
            <div style="background: rgba(56, 189, 248, 0.06); border-left: 3px solid #38BDF8; border-radius: 6px; padding: 0.7rem 0.9rem; margin-top: 0.75rem; font-size: 0.8rem; color: #CBD5E1; line-height: 1.45;">
                <strong style="color: #38BDF8;">ℹ️ Confidence Limitation:</strong> Softmax probabilities and top-two margins are uncalibrated model outputs using provisional thresholds. They do not guarantee prediction correctness or constitute calibrated clinical probability.
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif cf_exec_status == "BLOCKED_BY_CLASSIFICATION":
        st.markdown(
            """
            <div style="background-color: #1E293B; border: 1px dashed rgba(255, 255, 255, 0.1); border-radius: 10px; padding: 1rem 1.2rem; color: #94A3B8; font-size: 0.88rem;">
                <span>ℹ️ Confidence Evaluation Skipped:</span>
                Confidence assessment was blocked because upstream classification was halted or rejected.
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif cf_exec_status == "FAILED_CONFIDENCE":
        st.markdown(
            f"""
            <div style="background-color: #1E293B; border: 1px solid #F59E0B; border-radius: 10px; padding: 1rem 1.2rem; color: #FCD34D; font-size: 0.88rem;">
                <strong>⚠️ Confidence Assessment Unavailable (Human Review Required):</strong> {cf_data.get('error_message') or 'Confidence evaluation failed safely.'}
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.info("Confidence assessment metadata is unavailable for this record (legacy screening format).")

    # 5.5 Report Presentation and Genuine Downloads
    st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)
    st.markdown("#### 4. Screening Audit & Report Downloads")

    json_p = sel.get("json_path")
    md_p = sel.get("markdown_path")

    json_bytes = None
    md_text = None

    down_col1, down_col2 = st.columns(2)
    with down_col1:
        if json_p and Path(json_p).exists():
            try:
                with open(json_p, "r", encoding="utf-8") as f:
                    json_bytes = f.read()
                st.download_button(
                    label="📥 Download JSON Audit Ledger",
                    data=json_bytes,
                    file_name=Path(json_p).name,
                    mime="application/json",
                    use_container_width=True,
                )
            except Exception as e:
                st.error(f"Error reading JSON audit file: {e}")
        else:
            st.warning("⚠️ Original JSON audit report file is missing on disk.")

    with down_col2:
        if md_p and Path(md_p).exists():
            try:
                with open(md_p, "r", encoding="utf-8") as f:
                    md_text = f.read()
                st.download_button(
                    label="📥 Download Markdown Clinical Report",
                    data=md_text,
                    file_name=Path(md_p).name,
                    mime="text/markdown",
                    use_container_width=True,
                )
            except Exception as e:
                st.error(f"Error reading Markdown report file: {e}")
        else:
            st.warning("⚠️ Original Markdown clinical report file is missing on disk.")

    if md_text:
        with st.expander("📄 View Rendered Markdown Screening Report", expanded=False):
            st.markdown(md_text)

    if json_bytes:
        with st.expander("🔍 View Serialized JSON Audit Ledger", expanded=False):
            st.json(sel.get("raw_data", {}))
