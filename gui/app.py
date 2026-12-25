#######################################################################################################################
#######################################################################################################################
# Title:        Python Deep Timeseries Simulation (PyDTS)
# Topic:        Black-Box Modeling
# File:         app.py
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
Browser GUI of the toolkit (runs locally). Start with 'python start_gui.py' or 'streamlit run gui/app.py' from the
root folder of the repository.
Pages:  1) Project:     run settings, input files, shared parameters; input data
        2) Modes:       workflow, parameters, inputs, theory, run and results of every operating mode
        3) Results:     browser of all results folders
        4) Help:        tutorials, documentation (docs/GUI.md) and parameter reference
The configuration is edited in the GUI and saved/loaded as JSON (sidebar); config workbooks can be imported.
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from gui import adapter as A
for p in [os.path.normpath(os.path.join(ROOT, s)) for s in A.SRC_PATHS]:
    if p not in sys.path:
        sys.path.insert(0, p)

import streamlit as st

from gui.core import config as conf
from gui.core import forms
from gui.core import tutorials as tut
from gui.core import style
from gui.views import docs, home, inputs, mode, project, results, tutorials
from gui.views.registry import PAGES

#######################################################################################################################
# Page
#######################################################################################################################
_logo = os.path.join(ROOT, A.LOGO or 'gui/assets/pydts.svg')
_icon = '_icon'.join(os.path.splitext(_logo)) if _logo else ''
_icon = _icon if os.path.isfile(_icon) else None
st.set_page_config(page_title=A.NAME, page_icon=_icon, layout='wide', initial_sidebar_state='auto')
if os.path.isfile(_logo):
    st.logo(_logo, size='medium', icon_image=_icon)
forms.cfg()
st.session_state.setdefault('runs', {})
st.session_state['_card_n'] = 0                                          # automatic keys restart per run
for _k, _v in (('_mode_page', False), ('_tools_page', False), ('_hide_n', 0), ('_ptab_depth', 0), ('_panel_n', 0),
               ('_interp_n', 0), ('_no_interp', []), ('_sym_pending', []),
               ('_tbox_n', 0), ('_tbox_depth', 0)):
    st.session_state[_k] = _v
st.session_state.setdefault('focus', True)                               # focus mode on by default
style.inject_css()


#######################################################################################################################
# Sidebar: configuration
#######################################################################################################################
def _import(upload):
    """Imports an uploaded JSON config or config workbook (once per file)."""
    if upload is None or st.session_state.get('imported') == upload.file_id:
        return
    try:
        name = os.path.splitext(upload.name)[0]
        if upload.name.lower().endswith('.json'):
            cfg = conf.from_json(upload.getvalue().decode('utf-8'))
        else:
            cfg = conf.from_xlsx(upload.getvalue(), forms.schema())
        forms.set_config(cfg, name)
        st.session_state.imported = upload.file_id
        st.toast(f"Configuration '{name}' imported", icon=':material/check:')
        st.rerun()
    except Exception as e:
        st.session_state.imported = upload.file_id
        st.sidebar.error(f"Import failed: {e}")


def _config_controls():
    saved = conf.list_configs()
    pick = st.selectbox("Saved configs", saved, index=saved.index(st.session_state.cfg_name)
                        if st.session_state.cfg_name in saved else 0, key='sb|pick')
    if st.button("Load", icon=':material/folder_open:', width='stretch', disabled=not saved):
        forms.set_config(conf.read_config(pick), pick)
        st.toast(f"Configuration '{pick}' loaded", icon=':material/check:')
        st.rerun()

    name = st.text_input("Save as", value=st.session_state.cfg_name, key='sb|name')
    if st.button("Save configuration", icon=':material/save:', width='stretch', type='primary'):
        f = conf.save_config(st.session_state.cfg, name)
        st.session_state.cfg_name = os.path.splitext(os.path.basename(f))[0]
        st.toast(f"Saved to {A.CONFIG_DIR}/{os.path.basename(f)}", icon=':material/check:')
        st.rerun()

    st.download_button("Download JSON", conf.to_json(st.session_state.cfg),
                       file_name=f"{st.session_state.cfg_name}.json", mime='application/json',
                       icon=':material/download:', width='stretch')
    _import(st.file_uploader("Import config (.json or .xlsx)", type=['json', 'xlsx'], key='sb|up'))
    if st.button("Reset all to defaults", icon=':material/restart_alt:', type='tertiary'):
        forms.set_config(conf.default_config(), 'default')
        st.rerun()



def _sidebar_settings():
    st.toggle("Focus mode", key='focus', help="Hide extra tables, chart explanations and footnotes.")
    st.toggle("Expert mode", key='expert', help="Show the full workflow, all parameters, data inspection, theory and detailed results.")

    runs = st.session_state.runs
    if runs:
        st.markdown("**Runs in this session**")
        for m, r in sorted(runs.items()):
            icon = ':material/error:' if r.get('error') else ':material/check_circle:'
            st.caption(f"{icon} {conf.MODE_TITLES[m]} · {r['time'][11:]} · {r['duration']:.0f} s")


# Navigation
multi = len(A.MODES) > 1
PAGES.update({m: st.Page(mode.make_page(m), title=f"{m} · {d['title']}" if multi else d['title'], icon=d['icon'],
                         url_path=f"mode{m}") for m, d in A.MODES.items()})
PAGES['results'] = st.Page(results.page, title='Saved runs', icon=':material/folder_data:', url_path='results')
TOOLS = {}
for _url, (_mod, _title, _icon) in A.TOOLS.items():
    try:
        _m = __import__(f"gui.views.tools.{_mod}", fromlist=['page'])
        TOOLS[_url] = st.Page(_m.page, title=_title, icon=_icon, url_path=_url)
        PAGES[_url] = TOOLS[_url]
    except ImportError as _e:                                         # a tool page that is not available is skipped
        st.sidebar.caption(f"{_title}: {_e}")
PAGES['home'] = st.Page(home.page, title='Start', icon=':material/home:', default=True)
PAGES['setup'] = st.Page(project.page, title='Project setup', icon=':material/settings:', url_path='setup')
PAGES['data'] = st.Page(inputs.page, title='Input data', icon=':material/table_chart:', url_path='data')
PAGES['docs'] = st.Page(docs.page, title='Documentation', icon=':material/menu_book:', url_path='docs')
if tut.TUTORIALS:
    PAGES['tutorials'] = st.Page(tutorials.page, title='Tutorials', icon=':material/school:', url_path='tutorials')

page = st.navigation(list(PAGES.values()), position='hidden')
with st.sidebar:
    with st.container(key='workbench-nav'):
        st.page_link(PAGES['home'])
        st.html('<div class="nav-group">Project</div>')
        st.page_link(PAGES[0], label="Model prediction", icon=':material/monitoring:')
        for key in ('setup', 'data', 'results'):
            st.page_link(PAGES[key])
        st.html('<div class="nav-group">Optimisation</div>')
        st.page_link(PAGES[1], label="Hyperparameters")
        st.page_link(PAGES[2], label="Window grid")
        if TOOLS:
            with st.expander("Theory & tools", icon=':material/construction:', expanded=page in TOOLS.values()):
                for tool in TOOLS.values():
                    st.page_link(tool)
        help_pages = [PAGES[k] for k in ('tutorials', 'docs') if k in PAGES]
        with st.expander("Help", icon=':material/help:', expanded=page in help_pages):
            for help_page in help_pages:
                st.page_link(help_page)

    st.html('<div class="nav-group">Configuration</div>')
    with st.expander(st.session_state.cfg_name, icon=':material/tune:'):
        _config_controls()
    st.html('<div class="nav-group">View</div>')
    _sidebar_settings()

page.run()
