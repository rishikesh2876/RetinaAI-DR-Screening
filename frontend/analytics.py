"""Model Analytics page: Verified APTOS internal evaluation results and metrics."""

import json
from pathlib import Path
import pandas as pd
from PIL import Image
import streamlit as st

from frontend.components.header import render_header
from frontend.components.result_card import render_metric_card


def render_analytics() -> None:
    """Renders the comprehensive performance analytics for the selected ViT-Tiny model."""
    render_header(subtitle="Official Internal Test Benchmark & Class-Wise Performance")

    st.markdown("### 📈 Model Evaluation Performance (APTOS 2019 Internal Test Set)")
    st.markdown(
        "<p style='color: #94A3B8; font-size: 0.9rem; margin-top: -8px;'>"
        "Displays frozen evaluation metrics computed on the 550-sample internal test split. "
        "All values are read directly from Milestone 5 evaluation artifacts."
        "</p>",
        unsafe_allow_html=True,
    )

    metrics_file = Path("outputs/final_evaluation/final_test_metrics.json")
    
    if not metrics_file.exists():
        st.warning("Official evaluation metrics file (`outputs/final_evaluation/final_test_metrics.json`) was not found.")
        return

    try:
        with open(metrics_file, "r", encoding="utf-8") as f:
            metrics_data = json.load(f)
    except Exception as e:
        st.error(f"Error loading evaluation metrics: {e}")
        return

    # =========================================================================
    # Section 1: Benchmark Summary Cards
    # =========================================================================
    acc = round(metrics_data.get("accuracy", 0.0) * 100, 2)
    qwk = round(metrics_data.get("quadratic_weighted_kappa", 0.0), 4)
    macro_f1 = round(metrics_data.get("macro_f1", 0.0) * 100, 2)
    test_n = metrics_data.get("total_test_samples", 550)

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_metric_card(
            title="Test Accuracy",
            value=f"{acc}%",
            subtitle=f"{metrics_data.get('total_correct_predictions', 450)} / {test_n} Correct",
            badge_text="5-Class",
            accent_color="#10B981",
            icon="🎯",
        )
    with m2:
        render_metric_card(
            title="Quadratic Weighted Kappa",
            value=f"{qwk}",
            subtitle="Clinical Agreement (Ordinal)",
            badge_text="Substantial",
            accent_color="#38BDF8",
            icon="⚖️",
        )
    with m3:
        render_metric_card(
            title="Macro F1-Score",
            value=f"{macro_f1}%",
            subtitle="Unweighted Average across 5 Grades",
            badge_text="Macro",
            accent_color="#2DD4BF",
            icon="📊",
        )
    with m4:
        render_metric_card(
            title="Test Samples",
            value=f"{test_n}",
            subtitle="Frozen 15% Internal Test Split",
            badge_text="Unseen",
            accent_color="#F59E0B",
            icon="🔬",
        )

    st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)

    # =========================================================================
    # Section 2: Grade-Wise Performance Table
    # =========================================================================
    st.markdown("#### 📑 Grade-Wise Performance Breakdown")
    
    grade_stats = metrics_data.get("grade_wise_statistics", {})
    if grade_stats:
        rows = []
        for g_key, g_val in grade_stats.items():
            rows.append({
                "DR Grade": f"Grade {g_val.get('grade')}",
                "Clinical Severity Label": g_val.get("class_name"),
                "Test Support (N)": g_val.get("support"),
                "Correct (TP)": g_val.get("correct_predictions"),
                "Precision": f"{g_val.get('precision', 0.0) * 100:.2f}%",
                "Recall (Sensitivity)": f"{g_val.get('recall', 0.0) * 100:.2f}%",
                "F1-Score": f"{g_val.get('f1_score', 0.0) * 100:.2f}%",
            })
        df_grades = pd.DataFrame(rows)
        st.dataframe(df_grades, use_container_width=True, hide_index=True)

    st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)

    # =========================================================================
    # Section 3: Confusion Matrix & Class-Wise Visualizations
    # =========================================================================
    st.markdown("#### 🔍 Confusion Matrix & Error Distributions")
    
    cm_col1, cm_col2 = st.columns(2)
    
    cm_path = Path("outputs/final_evaluation/final_test_confusion_matrix.png")
    norm_cm_path = Path("outputs/final_evaluation/final_test_normalized_confusion_matrix.png")
    
    with cm_col1:
        if cm_path.exists():
            st.image(str(cm_path), caption="Raw Prediction Confusion Matrix (N=550)", use_container_width=True)
        else:
            st.info("Raw confusion matrix image not found.")
            
    with cm_col2:
        if norm_cm_path.exists():
            st.image(str(norm_cm_path), caption="Normalized Confusion Matrix (Recall Rates)", use_container_width=True)
        else:
            st.info("Normalized confusion matrix image not found.")

    # Model comparison banner
    comp_dash = Path("outputs/model_comparison/cnn_vs_vit_comprehensive_dashboard.png")
    if comp_dash.exists():
        st.markdown("<div style='margin-top: 1rem;'></div>", unsafe_allow_html=True)
        with st.expander("📊 View CNN vs ViT Architecture Comparison Dashboard", expanded=False):
            st.image(str(comp_dash), caption="Comprehensive EfficientNet-B0 vs ViT-Tiny Comparison", use_container_width=True)
