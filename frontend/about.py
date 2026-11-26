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
        **RetinaAI** is an agentic, explainable deep learning research framework designed to assist automated 
        screening for **Diabetic Retinopathy (DR)** from digital color retinal fundus photographs.
        
        The project addresses two fundamental bottlenecks in automated medical screening:
        1. **Black-box opacity:** Standard convolutional and vision transformer models produce predictions without transparent visual justification. RetinaAI embeds **Attention Rollout** to trace internal self-attention across all transformer layers.
        2. **Fragility to poor image quality:** Real-world clinic images frequently suffer from motion blur, uneven illumination, or incorrect framing. RetinaAI introduces an autonomous **Four-Agent Architecture** that filters ungradable images before inference.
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
    # Section 3: Explainable AI Methodology
    # =========================================================================
    st.markdown("### 💡 Attention Rollout Explainability")
    st.markdown(
        """
        Conventional class activation maps (CAM / Grad-CAM) require convolutional feature maps and gradient backpropagation. 
        Because Vision Transformers rely on multi-head self-attention mechanisms between discrete spatial tokens, 
        RetinaAI computes **Attention Rollout** (Abnar & Zuidema, 2020):
        
        1. **Attention Matrix Extraction:** Raw $197 \times 197$ self-attention matrices are captured from all 12 transformer encoder blocks during the forward pass.
        2. **Head Averaging:** Multi-head attention tensors are averaged across the 3 attention heads.
        3. **Identity Residual Addition:** The identity matrix $I$ is added to model residual skip connections: $A_{mod} = 0.5 \times A + 0.5 \times I$.
        4. **Matrix Multiplication Across Layers:** Attention is propagated sequentially from the input layer to the final layer: $R_{l} = A_{mod, l} \times R_{l-1}$.
        5. **Token Reshaping & Interpolation:** Attention from the `[CLS]` token to the 196 image patch tokens is reshaped into a $14 \times 14$ grid and bicubically interpolated to $224 \times 224$.
        6. **JET Color Overlay:** Blended with the original retinal image at $\alpha = 0.55$ to highlight clinical regions contributing most to the classification decision.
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
                <li>Visual attention heatmaps indicate mathematical token attribution and do not certify pathological lesion boundaries.</li>
                <li>All suspected ophthalmological conditions require comprehensive evaluation by a qualified ophthalmologist or optometrist.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
