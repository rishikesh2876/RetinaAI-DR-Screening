"""Top header banner and system disclaimer component for RetinaAI."""

import streamlit as st


def render_header(subtitle: str = "Agentic AI-Assisted Diabetic Retinopathy Screening") -> None:
    """Renders the standard RetinaAI header and non-clinical research disclaimer."""
    st.markdown(
        f"""
        <div style="margin-bottom: 1.5rem; padding-bottom: 1rem; border-bottom: 1px solid rgba(255, 255, 255, 0.08);">
            <div style="display: flex; justify-content: space-between; align-items: flex-end; flex-wrap: wrap; gap: 10px;">
                <div>
                    <h1 style="margin: 0; font-size: 2.3rem; font-weight: 700; background: linear-gradient(135deg, #38BDF8 0%, #2DD4BF 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">
                        RetinaAI
                    </h1>
                    <p style="margin: 4px 0 0 0; color: #94A3B8; font-size: 1.02rem; font-weight: 400;">
                        {subtitle}
                    </p>
                </div>
                <div style="display: flex; gap: 8px; align-items: center;">
                    <span style="background: rgba(56, 189, 248, 0.12); color: #38BDF8; border: 1px solid rgba(56, 189, 248, 0.3); border-radius: 6px; padding: 4px 10px; font-size: 0.78rem; font-weight: 600;">
                        ViT-Tiny Engine
                    </span>
                    <span style="background: rgba(45, 212, 191, 0.12); color: #2DD4BF; border: 1px solid rgba(45, 212, 191, 0.3); border-radius: 6px; padding: 4px 10px; font-size: 0.78rem; font-weight: 600;">
                        4 Autonomous Agents
                    </span>
                    <span style="background: rgba(148, 163, 184, 0.12); color: #CBD5E1; border: 1px solid rgba(148, 163, 184, 0.3); border-radius: 6px; padding: 4px 10px; font-size: 0.78rem; font-weight: 600;">
                        Attention Rollout XAI
                    </span>
                </div>
            </div>
            
            <div style="margin-top: 1rem; padding: 0.75rem 1rem; background-color: rgba(30, 41, 59, 0.7); border-left: 4px solid #38BDF8; border-radius: 6px; color: #CBD5E1; font-size: 0.85rem; line-height: 1.45;">
                <strong style="color: #38BDF8;">Medical Research Disclaimer:</strong> 
                RetinaAI is a research prototype designed to assist diabetic retinopathy screening. Its outputs are not a substitute for professional ophthalmological diagnosis.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
