#######################################################################################################################
#######################################################################################################################
# Title:        Python Deep Timeseries Simulation (PyDTS)
# Topic:        Black-Box Modeling
# File:         mode.py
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
Three guided steps per method, with detailed controls and diagnostics in Expert mode.
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
from gui import adapter as A
from gui.core import files, forms, style, theory, workflow
from gui.core import viz_inputs as vi
from gui.core import viz_results as vr
from gui.views import concept, prediction
from gui.views.project import files_form, file_groups, active_files

from html import escape
import os

import streamlit as st

VIEW_ICONS = {'Workflow': ':material/account_tree:', 'Parameters': ':material/tune:', 'Inputs': ':material/table_chart:',
              'Theory': ':material/function:', 'Run': ':material/play_arrow:', 'Results': ':material/monitoring:'}


SIMPLE_VIEWS = ['Concept', 'Inputs', 'Results']
SIMPLE_LABELS = {'Concept': ':material/lightbulb: 1 · Concept', 'Inputs': ':material/edit_note: 2 · Inputs',
                 'Results': ':material/monitoring: 3 · Results'}


def views(m):
    if not forms.expert():
        return SIMPLE_VIEWS
    if m == 0:
        return ['Run', 'Results', 'Parameters', 'Inputs', 'Workflow', 'Theory']
    return (['Workflow'] if m in workflow.WORKFLOWS else []) + ['Parameters', 'Inputs'] + \
        (['Theory'] if m in theory.THEORY else []) + ['Run', 'Results']


#######################################################################################################################
# Theory
#######################################################################################################################
def theory_view(m):
    theory.THEORY[m](forms.cfg())


#######################################################################################################################
# Parameters
#######################################################################################################################
def parameters(m):
    d = A.MODES[m]
    labels = {'Dat': 'Datasets and preprocessing', 'Par': 'Model and windows', 'Mdl': 'Training and features'}
    for sec in [d['section'], *d.get('extra', [])]:
        with style.panel(labels.get(sec, sec), icon='tune'):
            forms.section(sec)
            if sec == d['section']:
                forms.reset_section(sec)



#######################################################################################################################
# Inputs
#######################################################################################################################
def inputs(m):
    cfg = forms.cfg()
    if active_files(cfg):
        with st.expander("Input files"):
            files_form(cfg, upload=False)
    if m in vi.INPUTS:
        vi.INPUTS[m](cfg)
        return
    fields = active_files(cfg)
    if not fields:
        st.info("This mode reads no input workbooks.")
        return
    title = next((g['title'] for g, _, a in file_groups(cfg) if a and g['title']), None)
    if title:
        st.caption(f"Input files of the **{title}** (selected by the topology).")
    for tab, (var, kind, label, _) in zip(st.tabs([f"{f[2]} · {cfg[A.RUN_SECTION].get(f[0])}" for f in fields]),
                                          fields):
        with tab:
            vi.workbook(kind[5:], cfg[A.RUN_SECTION].get(var), key=f"m{m}|{var}")


#######################################################################################################################
# Run
#######################################################################################################################
def _summary(m):
    cfg = forms.cfg()
    G = cfg[A.RUN_SECTION]
    rows = [('Run', f"{G.get('name', '')}  →  {os.path.relpath(A.results_root(cfg), A.ROOT)}/")]
    rows += [(label, str(G.get(var))) for var, kind, label, _ in active_files(cfg)]
    if A.MODES[m].get('sub'):
        rows.append(('Sub-mode', forms.option_label(*A.MODES[m]['sub'])))
    return rows


def run_view(m):
    cfg = forms.cfg()
    problem = None
    if m == 0 or not forms.expert():
        problem = prediction.editor(cfg, m)
        if problem:
            st.warning(problem, icon=':material/warning:')
    else:
        with style.panel("Run settings", icon='play_arrow'):
            for label, value in _summary(m):
                st.html(f'<div class="run-setting"><strong>{escape(label)}</strong><span>{escape(value)}</span></div>')
    exp = cfg['Exp']
    action_label = {1: "Optimise model", 2: "Run grid search"}.get(m, "Predict")
    if m == 0 and exp['train']:
        action_label = "Train and predict" if exp['test'] else "Train model"
    previous = st.session_state.runs.get(m)
    if problem:
        status_text = "Check your settings before running."
    elif previous is None:
        status_text = "Ready to run."
        if m == 0 and not exp['train']:
            status_text = f"Ready to predict with {cfg['Par']['model']} · {exp['name']}."
    elif previous.get('setup') != cfg:
        status_text = "Settings changed since the latest run in this session."
    elif previous.get('error'):
        status_text = "The latest run ended with an error."
    else:
        status_text = "The latest run used these settings."

    console = st.container()
    with st.container(key='run-action'):
        info, action = st.columns([3, 1], vertical_alignment='center')
        info.caption(status_text)
        start = action.button(action_label, disabled=bool(problem), type='primary', icon=':material/play_arrow:',
                              width='stretch', key=f"run|{m}")
    if start:
        with console:
            _run(cfg, m)


def _run(cfg, m):
    from gui.core.runner import run_mode
    with st.status(f"Running {A.MODES[m]['title']} …", expanded=forms.expert()) as status:
        box = st.empty()
        run = run_mode(cfg, m, forms.schema(), stream=lambda txt: box.code(txt[-8000:], language=None,
                                                                            height=380))
        if run['error']:
            status.update(label=f"Stopped with an error after {run['duration']:.1f} s", state='error')
        else:
            status.update(label=f"Finished in {run['duration']:.1f} s", state='complete', expanded=False)
    st.session_state.runs[m] = run
    try:
        files.save_run(run)
    except Exception as e:
        st.warning(f"The run could not be stored for the results browser: {e}")
    if not run['error']:
        st.session_state.pop(f"res|pick|{m}", None)
        st.session_state.pop(f"res|{m}|v", None)
        st.session_state[f"goto|{m}"] = 'Results'
        st.rerun()
    else:
        st.error(run['error'])
        with st.expander("Console log"):
            st.code(run['log'][-20000:], language=None)


#######################################################################################################################
# Results
#######################################################################################################################
def results_view(m):
    cfg = forms.cfg()
    root = A.results_root(cfg)
    latest = st.session_state.runs.get(m)
    lab = {}
    if latest:
        name = latest['setup']['Exp']['name']
        lab['session'] = f"{name} · {latest['time']} · {latest['duration']:.1f} s"
    for folder in files.list_runs('', root=root):
        if latest and folder in latest.get('folders', []):
            continue
        meta = files.run_meta(folder)
        if meta and meta.get('mode') == m:
            name = meta.get('name') or os.path.basename(folder).rsplit('_', 1)[0]
            lab[folder] = f"{name} · {meta['time']} · {meta.get('duration', 0):.1f} s"
    if not lab:
        if forms.expert():
            vr.run_view(None)
        else:
            st.info("Choose your settings in Inputs and run the method to see results here.")
            _to_inputs(m)
        return
    simple = not forms.expert()
    picker, display = (st, None) if simple else st.columns([2, 3], vertical_alignment='center')
    sel = picker.selectbox("Saved run", list(lab), format_func=lambda o: lab[o], key=f"res|pick|{m}",
                           label_visibility='collapsed')
    run = st.session_state.runs[m] if sel == 'session' else files.load_run(sel)
    if run and run.get('setup') and run['setup'] != cfg:
        st.caption(":material/history: This result used an earlier configuration.")
    vr.run_view(run, key=f"res|{m}", display=display, simple=simple)


#######################################################################################################################
# Page
#######################################################################################################################
def _to_inputs(m, width="content"):
    if st.button("Go to inputs", key=f"to-inputs|{m}", width=width, icon=':material/arrow_forward:', type='primary'):
        st.session_state[f"goto|{m}"] = 'Run'
        st.rerun()


def _navigation(m):
    """Translate the selected step when switching between the two sets of controls."""
    expert = forms.expert()
    options = views(m)
    key, other = f"view|{m}|{expert}", f"view|{m}|{not expert}"
    target = st.session_state.pop(f"goto|{m}", None)
    if target is None and other in st.session_state:
        previous = st.session_state[other]
        if expert:
            target = {'Concept': 'Workflow', 'Inputs': 'Run'}.get(previous, previous)
        else:
            target = {'Workflow': 'Concept', 'Theory': 'Concept', 'Parameters': 'Inputs'}.get(previous, previous)
    if target == 'Run' and not expert:
        target = 'Inputs'
    if target in options:
        st.session_state[key] = target
    if st.session_state.get(key) not in options:
        st.session_state[key] = options[0]

    labels = SIMPLE_LABELS
    if expert:
        labels = {v: f"{VIEW_ICONS[v]} {'Predict' if v == 'Run' and m == 0 else v}" for v in options}
    with st.container(key='expert-nav' if expert else 'simple-nav'):
        return st.segmented_control("View", options, key=key, label_visibility='collapsed',
                                    format_func=labels.get, width='content' if expert else 'stretch') or options[0]


def make_page(m):
    def page():
        d = A.MODES[m]
        st.session_state['_mode_page'] = True
        if A.MODE_VAR:
            forms.cfg()[A.RUN_SECTION][A.MODE_VAR] = m
        style.page_head(d['title'], None if m == 0 and forms.expert() else d['text'])
        view = _navigation(m)
        if view == 'Concept':
            concept.view(m, forms.cfg())
            with st.container(key='run-action'):
                info, action = st.columns([3, 1], vertical_alignment='center')
                info.caption("Next, choose your model and data.")
                with action:
                    _to_inputs(m, width="stretch")
        elif view == 'Inputs' and not forms.expert():
            run_view(m)
        else:
            {'Workflow': workflow.view, 'Parameters': parameters, 'Inputs': inputs, 'Theory': theory_view,
             'Run': run_view, 'Results': results_view}[view](m)

    page.__name__ = f"mode{m}"
    return page
