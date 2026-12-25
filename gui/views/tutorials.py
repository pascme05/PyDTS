#######################################################################################################################
#######################################################################################################################
# Title:        Python Deep Timeseries Simulation (PyDTS)
# Topic:        Black-Box Modeling
# File:         tutorials.py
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
Tutorials page: guided scenarios for the operating modes (gui/core/tutorials.py). A tutorial loads its own config,
then the steps lead through the views of the mode page.
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
from gui import adapter as A
from gui.core import forms
from gui.core import tutorials as tut
from gui.core.style import page_head, panel, table
from gui.views.registry import PAGES

import pandas as pd
import streamlit as st

LEVEL_COL = {'Beginner': 'green', 'Intermediate': 'blue', 'Advanced': 'orange'}


#######################################################################################################################
# Helper
#######################################################################################################################
def _changes(t):
    """Readable table of the base config and the changes of a tutorial."""
    rows = [{'setting': 'base configuration', 'value': f"config/{t.get('base', 'default')}.json"}]
    runs = {var: label for var, _, label, _ in A.RUN_FIELDS}
    for k, v in t['changes'].items():
        label, (sec, *rest) = k, k.split('.')
        if sec == A.RUN_SECTION and len(rest) == 1:
            label = f"Run settings › {runs.get(rest[0], rest[0])}"
        elif len(rest) == 2:
            try:
                p = forms.find(sec, *rest)
                label = f"{sec} › {p['cat']} › {p['name']}"
                if p.get('options') and v in p['options']:
                    v = f"{v}: {p['options'][v]}"
                elif p.get('unit'):
                    v = f"{v} {p['unit']}"
            except KeyError:
                pass
        rows.append({'setting': label, 'value': '(empty)' if v is None else str(v)})
    return pd.DataFrame(rows)


def _load(t):
    forms.set_config(tut.load(t['id']), f"tutorials/{t['id']}")
    st.session_state[f"goto|{t['mode']}"] = 'Theory' if forms.expert() else 'Run'
    st.session_state['tutorial'] = t['id']


#######################################################################################################################
# Page
#######################################################################################################################
def page():
    page_head("Tutorials", "Loading a tutorial replaces your active settings. Save them in the sidebar first "
              "if you want to keep them.")
    lst = tut.TUTORIALS
    c1, c2 = st.columns([2, 5])
    with c1:
        ids = [t['id'] for t in lst]
        cur = st.session_state.get('tutorial')
        sel = st.radio("Tutorial", ids, index=ids.index(cur) if cur in ids else 0, key='tut|sel',
                       format_func=lambda i: next(t['title'] for t in lst if t['id'] == i),
                       label_visibility='collapsed')
    t = next(x for x in lst if x['id'] == sel)
    with c2:
        with panel(t['title'], icon='school'):
            st.markdown(f":{LEVEL_COL[t['level']]}-badge[{t['level']}] :gray-badge[:material/schedule: about "
                        f"{t['minutes']} min]")
            st.markdown(t['story'])
            st.markdown("**Learning goals**" + "".join(f"\n- {goal[0].upper() + goal[1:]}" for goal in t['goals']))
            if st.button("Load tutorial", type='primary', icon=':material/arrow_forward:', key='tut|load'):
                _load(t)
                st.switch_page(PAGES[t['mode']])
            if st.session_state.get('cfg_name') == f"tutorials/{t['id']}":
                st.caption(":material/check_circle: This tutorial is the active configuration.")
        t1, t2, t3, t4 = st.tabs(["Steps", "What you should see", "Exercises", "Settings of the tutorial"])
        with t1:
            if not forms.expert():
                st.caption("Turn on Expert mode for Workflow, Parameters, data inspection and Theory.")
            for i, s in enumerate(t['steps'], start=1):
                st.markdown(f"{i}. {s}")
        with t2:
            st.markdown(t['look'] or "–")
        with t3:
            for s in t['exercise']:
                st.markdown(f"- {s}")
        with t4:
            table(_changes(t), hide_index=True, width='stretch')
            st.caption(f"Config file: {A.CONFIG_DIR}/tutorials/{t['id']}.json — all other parameters are those of the "
                       f"base configuration. Load it in the sidebar or import it as JSON.")
