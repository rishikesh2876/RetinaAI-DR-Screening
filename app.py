"""RetinaAI Streamlit Application Entrypoint.

Main entry point orchestrating multi-page clinical screening dashboard,
global custom medical dark theme styling, and sidebar navigation.
"""

from pathlib import Path
import sys

# Ensure workspace root is in sys.path
WORKSPACE_ROOT = Path(__file__).resolve().parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

import streamlit as st

from frontend.components.sidebar import render_sidebar
from frontend.dashboard import render_dashboard
from frontend.screening import render_screening
from frontend.history import render_history
from frontend.analytics import render_analytics
from frontend.about import render_about


# =============================================================================
# 1. Page Configuration & Theme
# =============================================================================
st.set_page_config(
    page_title="RetinaAI - Clinical Screening Dashboard",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =============================================================================
# 2. Global Custom CSS Styles (Medical Dark Theme)
# =============================================================================
CUSTOM_CSS = """
<style>
    /* Dark Navy / Slate Application Background */
    .stApp {
        background-color: #0B132B;
        color: #F8FAFC;
    }
    
    /* Clean, Modern Font */
    html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background-color: #0F172A;
        border-right: 1px solid rgba(255, 255, 255, 0.08);
    }
    
    /* Radio button custom styling in navigation */
    div[role="radiogroup"] > label {
        background-color: transparent;
        padding: 8px 12px;
        border-radius: 8px;
        margin-bottom: 4px;
        transition: background-color 0.2s ease;
    }
    
    div[role="radiogroup"] > label:hover {
        background-color: rgba(255, 255, 255, 0.04);
    }
    
    /* Metrics and cards */
    div[data-testid="stMetricValue"] {
        font-family: monospace;
        color: #F8FAFC;
    }
    
    /* Streamlit buttons */
    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #0284C7 0%, #0D9488 100%);
        color: #FFFFFF;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 1.2rem;
        font-weight: 600;
        transition: transform 0.1s ease, box-shadow 0.2s ease;
    }
    
    div.stButton > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #0369A1 0%, #0F766E 100%);
        box-shadow: 0 4px 12px rgba(13, 148, 136, 0.3);
        border: none;
        color: #FFFFFF;
    }
    
    /* File uploader container */
    [data-testid="stFileUploader"] {
        background-color: #1E293B;
        border: 1px dashed rgba(255, 255, 255, 0.15);
        border-radius: 12px;
        padding: 1rem;
    }
    
    /* Expander styling */
    .streamlit-expanderHeader {
        background-color: #1E293B;
        border-radius: 8px;
        color: #CBD5E1 !important;
    }
    
    /* Hide default footer and hamburger menu */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# =============================================================================
# 3. Sidebar Navigation & Page Routing
# =============================================================================
def main() -> None:
    """Main routing controller for RetinaAI Streamlit application."""
    active_page = render_sidebar()

    if active_page == "Overview":
        render_dashboard()
    elif active_page == "New Screening":
        render_screening()
    elif active_page == "Screening History":
        render_history()
    elif active_page == "Model Analytics":
        render_analytics()
    elif active_page == "About RetinaAI":
        render_about()
    else:
        render_dashboard()


if __name__ == "__main__":
    main()
