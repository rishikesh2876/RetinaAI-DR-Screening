"""About RetinaAI: Academic project background, methodology, and research disclaimers."""

import streamlit as st
from frontend.components.header import render_header


def render_about() -> None:
    """Renders the comprehensive About RetinaAI research documentation page."""
    render_header(subtitle="Architecture, Methodology, and Research Limitations")

    # =========================================================================
    # Section 1: Project Overview
    # =========================================================================
    st.markdown("### 📖 About RetinaAI")
    st.markdown(
        """
        **RetinaAI** is an agentic deep learning research framework designed to assist automated 
        screening for **Diabetic Retinopathy (DR)** from digital color retinal fundus photographs.
        
        The active screening pipeline integrates four sequential specialist agents:
        1. **Image Quality Agent:** Evaluates technical image usability (Laplacian blur variance and mean retinal exposure) before neural network inference.
        2. **DR Classification Agent:** Performs five-class severity grading using a fine-tuned Vision Transformer (`ViT-Tiny`).
        3. **Confidence Agent:** Analyzes softmax probability distributions and top-two class separation margins to classify uncertainty (`HIGH`, `MODERATE`, `LOW`) and flag uncertain predictions for human review.
        4. **Screening Report Agent:** Consolidates structured outputs into reproducible JSON and Markdown audit reports.
        """
    )

    st.markdown("<div style='margin-top: 1.2rem;'></div>", unsafe_allow_html=True)

    # =========================================================================
    # Section 2: Technical Specifications Grid
    # =========================================================================
    st.markdown("### 🔬 Technical Specifications")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            """
            <div style="background-color: #1E293B; border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 12px; padding: 1.2rem; height: 100%;">
                <h4 style="color: #38BDF8; margin-top: 0; font-size: 1.05rem;">Vision Transformer Architecture</h4>
                <ul style="color: #CBD5E1; font-size: 0.85rem; line-height: 1.6; margin-bottom: 0; padding-left: 1.2rem;">
                    <li><strong>Backbone:</strong> <code>vit_tiny_patch16_224.augreg_in21k_ft_in1k</code></li>
                    <li><strong>Parameters:</strong> 5,525,381 trainable weights</li>
                    <li><strong>Patch Size:</strong> 16×16 pixels (196 image tokens + 1 class token)</li>
                    <li><strong>Transformer Layers:</strong> 12 encoder blocks</li>
                    <li><strong>Self-Attention Heads:</strong> 3 heads per layer</li>
                    <li><strong>Input Preprocessing:</strong> 224×224 RGB, dark-border perimeter cropping (tol=10, pad=0.01), Lanczos resizing, [-1, 1] normalization</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            """
            <div style="background-color: #1E293B; border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 12px; padding: 1.2rem; height: 100%;">
                <h4 style="color: #2DD4BF; margin-top: 0; font-size: 1.05rem;">Dataset & Split Partitions</h4>
                <ul style="color: #CBD5E1; font-size: 0.85rem; line-height: 1.6; margin-bottom: 0; padding-left: 1.2rem;">
                    <li><strong>Primary Cohort:</strong> APTOS 2019 Blindness Detection Dataset (3,662 images)</li>
                    <li><strong>Training Split:</strong> 2,562 samples (70%)</li>
                    <li><strong>Validation Split:</strong> 550 samples (15%)</li>
                    <li><strong>Internal Test Split:</strong> 550 samples (15%, evaluated strictly once)</li>
                    <li><strong>Class Distribution:</strong> Grade 0 (No DR), Grade 1 (Mild NPDR), Grade 2 (Moderate NPDR), Grade 3 (Severe NPDR), Grade 4 (Proliferative DR)</li>
                    <li><strong>External Validation Target:</strong> Messidor-2 (1,748 images, 874 subjects)</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)

    # =========================================================================
    # Section 3: Confidence Assessment Methodology
    # =========================================================================
    st.markdown("### 🎯 Confidence Assessment & Uncertainty Methodology")
    st.markdown(
        """
        Because neural network predictions can exhibit narrow margins between adjacent DR severity grades, 
        RetinaAI includes a dedicated **Confidence Agent** directly downstream of the ViT-Tiny classifier:
        
        1. **Top-Two Softmax Extraction:** Identifies the highest softmax probability ($p_1$) and runner-up class probability ($p_2$).
        2. **Margin Calculation:** Computes the separation margin $m = p_1 - p_2$ between the top two grades.
        3. **Provisional Confidence Tiers (Validation-Derived):** Evaluated on the APTOS validation split ($N=550$):
           - **HIGH:** $p_1 \\ge 0.85$ and $m \\ge 0.50$ (meets provisional confidence and margin criteria).
           - **LOW:** $p_1 < 0.65$ or $m < 0.25$ (elevated uncertainty; automatically sets `requires_human_review = True`).
           - **MODERATE:** Intermediate probability or margin values (cautious interpretation advised).
        4. **Safe Failure Fallback:** If confidence evaluation fails or encounters an invalid distribution, the agent never silently marks predictions `HIGH` and safely flags `requires_human_review = True`.
        
        *(Note: Offline Attention Rollout scripts and earlier XAI research outputs remain archived in the repository as standalone research components and are not executed as an active screening agent.)*
        """
    )

    st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)

    # =========================================================================
    # Section 4: Research Limitations & Disclaimers
    # =========================================================================
    st.markdown("### ⚠️ Clinical Disclaimers & Research Limitations")
    st.markdown(
        """
        <div style="background-color: rgba(239, 68, 68, 0.08); border: 1px solid rgba(239, 68, 68, 0.25); border-radius: 10px; padding: 1.25rem;">
            <div style="color: #EF4444; font-weight: 700; font-size: 0.95rem; margin-bottom: 6px;">Important Regulatory & Clinical Notice</div>
            <p style="color: #CBD5E1; font-size: 0.85rem; line-height: 1.5; margin: 0;">
                RetinaAI is an academic deep learning research prototype. It has <strong>not</strong> been evaluated in prospective clinical trials, 
                has <strong>not</strong> received approval from regulatory bodies (such as the US FDA, European CE Mark, or CDSCO), 
                and must <strong>not</strong> be utilized as an autonomous diagnostic instrument or medical device.
            </p>
            <ul style="color: #94A3B8; font-size: 0.82rem; margin: 8px 0 0 0; padding-left: 1.2rem; line-height: 1.5;">
                <li>Predictions represent statistical model inferences derived from the APTOS 2019 dataset distribution.</li>
                <li>Confidence scores are uncalibrated softmax probabilities, do not guarantee prediction correctness, and do not detect all model errors.</li>
                <li>The Confidence Agent does not perform multi-model disagreement detection or generate clinical referral or treatment decisions.</li>
                <li>All suspected ophthalmological conditions require comprehensive evaluation by a qualified ophthalmologist or optometrist.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
