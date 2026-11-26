"""Sidebar navigation and global system metadata component."""

from typing import Tuple
import streamlit as st
import torch


def render_sidebar() -> str:
    """Renders the sidebar navigation, system status, and returns the selected page."""
    with st.sidebar:
        # App Logo & Branding
        st.markdown(
            """
            <div style="padding: 0.5rem 0 1.2rem 0; border-bottom: 1px solid rgba(255, 255, 255, 0.08); margin-bottom: 1.2rem;">
                <div style="display: flex; align-items: center; gap: 10px;">
                    <span style="font-size: 1.8rem;">👁️</span>
                    <div>
                        <div style="font-size: 1.35rem; font-weight: 700; color: #F8FAFC; letter-spacing: -0.02em;">
                            Retina<span style="color: #38BDF8;">AI</span>
                        </div>
                        <div style="font-size: 0.72rem; color: #94A3B8; text-transform: uppercase; letter-spacing: 0.08em; font-weight: 600;">
                            Clinical AI Screening
                        </div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Navigation Menu
        st.markdown(
            '<div style="font-size: 0.75rem; font-weight: 600; text-transform: uppercase; color: #64748B; letter-spacing: 0.08em; margin-bottom: 0.5rem;">Navigation</div>',
            unsafe_allow_html=True,
        )
        
        pages = [
            "📊 Overview",
            "🔍 New Screening",
            "📋 Screening History",
            "📈 Model Analytics",
            "ℹ️ About RetinaAI",
        ]
        
        selected = st.radio(
            label="Navigation Menu",
            options=pages,
            label_visibility="collapsed",
            index=0,
        )
        
        # Strip icon to get clean page key
        clean_page = selected.split(" ", 1)[1] if " " in selected else selected

        # System Hardware & Engine Specifications
        st.markdown(
            """
            <div style="margin-top: 2rem; padding-top: 1rem; border-top: 1px solid rgba(255, 255, 255, 0.08);">
                <div style="font-size: 0.75rem; font-weight: 600; text-transform: uppercase; color: #64748B; letter-spacing: 0.08em; margin-bottom: 0.8rem;">System Engine</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        
        device_name = "NVIDIA RTX 4050 (CUDA)" if torch.cuda.is_available() else "CPU"
        
        st.markdown(
            f"""
            <div style="background-color: #0F172A; border: 1px solid rgba(255, 255, 255, 0.06); border-radius: 8px; padding: 0.85rem; font-size: 0.78rem;">
                <div style="display: flex; justify-content: space-between; margin-bottom: 6px;">
                    <span style="color: #94A3B8;">Model:</span>
                    <span style="color: #38BDF8; font-weight: 600; font-family: monospace;">ViT-Tiny (5.5M)</span>
                </div>
                <div style="display: flex; justify-content: space-between; margin-bottom: 6px;">
                    <span style="color: #94A3B8;">Weights:</span>
                    <span style="color: #10B981; font-weight: 600; font-family: monospace;">Frozen (Eval)</span>
                </div>
                <div style="display: flex; justify-content: space-between; margin-bottom: 6px;">
                    <span style="color: #94A3B8;">Resolution:</span>
                    <span style="color: #CBD5E1; font-family: monospace;">224×224 RGB</span>
                </div>
                <div style="display: flex; justify-content: space-between; margin-bottom: 6px;">
                    <span style="color: #94A3B8;">Agents:</span>
                    <span style="color: #2DD4BF; font-weight: 600;">4 / 4 Active</span>
                </div>
                <div style="display: flex; justify-content: space-between;">
                    <span style="color: #94A3B8;">Device:</span>
                    <span style="color: #CBD5E1; font-family: monospace;">{device_name}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Non-clinical notice in sidebar footer
        st.markdown(
            """
            <div style="margin-top: 1.8rem; font-size: 0.72rem; color: #64748B; line-height: 1.4; text-align: center;">
                Academic DL Project<br>
                Deep Learning Research Prototype<br>
                <em>Non-Diagnostic Demonstration</em>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return clean_page
