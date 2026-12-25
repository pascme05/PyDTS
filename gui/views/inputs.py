#######################################################################################################################
#######################################################################################################################
# Title:        Python Deep Timeseries Simulation (PyDTS)
# Topic:        Black-Box Modeling
# File:         inputs.py
# Date:         25.11.2026
# Author:       Dr. Pascal A. Schirmer
# Version:      V.1.0
# Copyright:    Pascal Schirmer
#######################################################################################################################
#######################################################################################################################

#######################################################################################################################
# Function Description
#######################################################################################################################
"""
Input data page: browser of the datasets in data/ (the datasets of the configuration first) with overview, signals,
split and correlation (gui/core/viz_inputs.dataset_view).
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
import streamlit as st

from gui.core import forms, style
from gui.core import viz_inputs as vi


#######################################################################################################################
# Page
#######################################################################################################################
def page():
    style.page_head("Input data", "Inspect signals, data splits, and correlations. Datasets in the active "
                    "configuration are listed first.")
    with st.expander("Supported data formats", icon=':material/description:'):
        st.markdown("Use XLSX datasets with input, output, and units tables, or MAT files with input, output, "
                    "labelInp, labelOut, unitInp, and unitOut. Include time and ID columns in the input and output "
                    "tables. Choose the file type in Model prediction under Inputs (Predict in Expert mode).")
    vi.dataset_view(forms.cfg(), key='in')
