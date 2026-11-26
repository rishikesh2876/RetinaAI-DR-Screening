"""Reusable result cards, agent status cards, and metric containers."""

from typing import Optional
import streamlit as st


def render_metric_card(
    title: str,
    value: str,
    subtitle: Optional[str] = None,
    badge_text: Optional[str] = None,
    accent_color: str = "#38BDF8",
    icon: Optional[str] = None,
) -> None:
    """Renders a styled statistic card with dark theme styling."""
    icon_html = f'<span style="font-size: 1.4rem; margin-right: 8px;">{icon}</span>' if icon else ""
    badge_html = f'<span style="background: rgba(56, 189, 248, 0.12); color: {accent_color}; padding: 2px 8px; border-radius: 9999px; font-size: 0.72rem; font-weight: 600;">{badge_text}</span>' if badge_text else ""
    sub_html = f'<div style="color: #94A3B8; font-size: 0.8rem; margin-top: 4px;">{subtitle}</div>' if subtitle else ""
    
    st.markdown(
        f"""
        <div style="background-color: #1E293B; border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 12px; padding: 1.2rem; height: 100%; box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.2);">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                <span style="color: #94A3B8; font-size: 0.85rem; font-weight: 500; text-transform: uppercase; letter-spacing: 0.05em;">{title}</span>
                {badge_html}
            </div>
            <div style="display: flex; align-items: baseline;">
                {icon_html}
                <span style="color: #F8FAFC; font-size: 1.75rem; font-weight: 700; font-family: monospace;">{value}</span>
            </div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_agent_card(
    name: str,
    role: str,
    status: str,
    description: str,
    icon: str = "🤖",
    metrics_summary: Optional[str] = None,
) -> None:
    """Renders a card representing one of the four specialist agents."""
    status_dot = "#10B981" if status.upper() in ("ONLINE", "READY", "ACTIVE", "VERIFIED") else "#F59E0B"
    metrics_html = f'<div style="margin-top: 8px; padding-top: 8px; border-top: 1px solid rgba(255, 255, 255, 0.06); font-size: 0.78rem; color: #38BDF8; font-family: monospace;">{metrics_summary}</div>' if metrics_summary else ""
    
    st.markdown(
        f"""
        <div style="background-color: #1E293B; border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 12px; padding: 1.1rem; height: 100%;">
            <div style="display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 8px;">
                <div style="display: flex; align-items: center; gap: 8px;">
                    <span style="font-size: 1.3rem;">{icon}</span>
                    <div>
                        <div style="color: #F8FAFC; font-weight: 600; font-size: 0.95rem;">{name}</div>
                        <div style="color: #38BDF8; font-size: 0.75rem; font-weight: 500;">{role}</div>
                    </div>
                </div>
                <span style="display: inline-flex; align-items: center; gap: 4px; background: rgba(16, 185, 129, 0.1); color: #34D399; padding: 2px 8px; border-radius: 9999px; font-size: 0.72rem; font-weight: 600;">
                    <span style="width: 6px; height: 6px; border-radius: 50%; background-color: {status_dot};"></span>
                    {status}
                </span>
            </div>
            <p style="color: #94A3B8; font-size: 0.82rem; margin: 0; line-height: 1.4;">
                {description}
            </p>
            {metrics_html}
        </div>
        """,
        unsafe_allow_html=True,
    )
