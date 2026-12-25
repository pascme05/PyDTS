#######################################################################################################################
#######################################################################################################################
# Title:        Python Deep Timeseries Simulation (PyDTS)
# Topic:        Black-Box Modeling
# File:         results.py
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
Results browser: all results folders of all projects (also runs started with start.py). GUI runs are restored
interactively, all other runs show their figures, reports and data files.
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
from gui import adapter as A
from gui.core import files, forms
from gui.core import viz_results as vr
from gui.core.config import MODE_TITLES, to_json
from gui.core.style import page_head, table

import os
import time

import pandas as pd
import streamlit as st


#######################################################################################################################
# Page
#######################################################################################################################
def page():
    page_head("Saved runs", "Select a run to inspect its predictions, figures and files.")
    root = A.results_root(forms.cfg())
    runs = [folder for folder in files.list_runs('', root=root)
            if os.path.isfile(os.path.join(folder, files.GUI_META))]
    runs.extend(folder for folder in files.list_runs('') if folder != root and os.listdir(folder))
    runs.sort(key=os.path.getmtime, reverse=True)
    if not runs:
        st.info("Your first prediction will appear here.")
        return

    rows = []
    for f in runs:
        meta = files.run_meta(f) or {}
        rf = files.run_files(f)
        rows.append({'folder': os.path.basename(f), 'mode': MODE_TITLES.get(meta.get('mode'), '–'),
                     'started': meta.get('time') or time.strftime('%Y-%m-%d %H:%M',
                                                                  time.localtime(os.path.getmtime(f))),
                     'source': 'GUI' if meta else 'script', 'figures': len(rf['figures']),
                     'status': 'error' if meta.get('error') else 'ok'})
    sel = table(pd.DataFrame(rows), hide_index=True, on_select='rerun', selection_mode='single-row', key='rb|table',
                height=min(260, 40 + 35 * len(rows)))
    idx = sel.selection.rows[0] if sel and sel.selection.rows else 0
    folder = runs[idx if idx < len(runs) else 0]
    st.subheader(os.path.basename(folder))

    run = None
    try:
        run = files.load_run(folder)
    except Exception as e:
        st.warning(f"Stored data could not be restored ({e}); showing the files only.")
    if run is None:
        vr.gallery({'folders': [folder]}, key='rb|g')
        return
    vr.run_view(run, key='rb|run')
    if run.get('setup'):
        with st.expander("Configuration of this run"):
            st.download_button("Download as config JSON", to_json(run['setup']),
                               file_name=f"{os.path.basename(folder)}.json", icon=':material/download:')
            if st.button("Load into the GUI", icon=':material/input:'):
                forms.set_config(run['setup'], os.path.basename(folder))
                st.toast("Configuration loaded", icon=':material/check:')
                st.rerun()
