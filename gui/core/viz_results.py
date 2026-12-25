#######################################################################################################################
#######################################################################################################################
# Title:        Python Deep Timeseries Simulation (PyDTS)
# Topic:        Black-Box Modeling
# File:         viz_results.py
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
Results of a PyDTS run. The adapter records the test predictions (wrapper around src.test.performance), the feature
ranking and the training log. A result answers in the OPTELIA order: summary panel (answer, key figures, what it
means), then one tab per question (accuracy per output, time series, error, scatter, training, features), each in a
panel with its interpretation. The metrics are the ones of PyDTS (src/general/performance.py); the matplotlib figures
of PyDTS stay available under 'Figures & files'.
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from gui.core import files
from gui.core.present import tiles, qtabs, interpretation
from gui.core.style import show, line, table, fmt, downsample, SERIES, panel

METRICS = ['ACC', 'F1', 'R2', 'TECA', 'RMSE', 'MAE', 'MAX', 'EST', 'TRUE']
MET_HELP = {'ACC': "Accuracy of the on/off states (output > Data › threshold).", 'F1': "F1 score of the on/off states.",
            'R2': "Coefficient of determination: share of the variance explained (1 = perfect).",
            'TECA': "Total energy correctly assigned: 1 − Σ|ŷ − y| / (2 Σ|y|).",
            'RMSE': "Root mean square error √mean((ŷ − y)²).", 'MAE': "Mean absolute error mean|ŷ − y|.",
            'MAX': "Largest absolute error max|ŷ − y|.", 'EST': "Share of the predicted sum Σ|ŷ| in the total.",
            'TRUE': "Share of the measured sum Σ|y| in the total."}


#######################################################################################################################
# Helper
#######################################################################################################################
def _unit(u):
    u = str(u or '').strip()
    return {'degC': '°C', 'deC': '°C', 'sec': 's', '-': '', 'nan': ''}.get(u, u)


def _eunit(u):
    """Unit of an error (differences of °C are K)."""
    u = _unit(u)
    return 'K' if u == '°C' else u


def _tscale(sec):
    for f, u in ((86400, 'd'), (3600, 'h'), (60, 'min')):
        if sec >= 3 * f:
            return f, u
    return 1, 's'


#######################################################################################################################
# Mode renderer
#######################################################################################################################
def mode0(data, setup, key, simple=False):
    tests = data.get('tests') or []
    if not tests:
        st.info("This run has no predictions. Enable testing to compare the model with measured values.")
        _training(data, key, standalone=True)
        return
    results = np.mean([t['result'] for t in tests], axis=0)
    out = list(data.get('out') or [])
    if len(out) != len(results):
        out = [f"y{i + 1}" for i in range(len(results))]
    units = list(data.get('units') or [])
    if len(units) != len(out):
        units = [''] * len(out)
    scores = pd.DataFrame(results, columns=METRICS[:results.shape[1]], index=out)
    reg = (setup or {}).get('Par', {}).get('method', 0) == 0
    controls = st.columns([3, 2, 2] if len(tests) > 1 else [3, 1], vertical_alignment='bottom')
    o = controls[0].selectbox("Output", out, key=f"{key}|ts|o")
    k = 0
    if len(tests) > 1:
        k = controls[1].selectbox("Test", range(len(tests)), format_func=lambda i: f"Test {i + 1}",
                                  key=f"{key}|fold")
    j = out.index(o)
    test = tests[k]
    yT, yP = test['yTrue'], test['yPred']
    n = len(yT)
    if n == 0:
        st.info("The test contains no samples.")
        return
    stride = int(test.get('stride', 1))
    fs = float(data.get('fs') or 1) / stride
    ts, tu = _tscale(n / fs)
    time = np.arange(n) / fs / ts
    error = yP[:, j] - yT[:, j]
    unit, eu = _unit(units[j]), _eunit(units[j])
    values = dict(zip(METRICS, test['result'][j]))
    suffix = f" [{unit}]" if unit else ""
    export = pd.DataFrame({f"Time [{tu}]": time, f"Measured{suffix}": yT[:, j], f"Predicted{suffix}": yP[:, j],
                           f"Error [{eu}]" if eu else "Error": error})
    controls[-1].download_button("Export CSV", export.to_csv(index=False), file_name=f"{o}_test_{k + 1}.csv",
                                 mime='text/csv', icon=':material/download:', width='stretch', key=f"{key}|csv")
    if stride > 1:
        st.caption(f"The chart and CSV use one sample in {stride}. Scores cover the full test.")
    finite = error[np.isfinite(error)]
    if reg and len(finite):
        bias = finite.mean()
        if np.isclose(bias, 0):
            st.markdown("Mean prediction and mean measurement agree across the test.")
        else:
            direction = "above" if bias > 0 else "below"
            period = "Across the test" if stride == 1 else "Across the saved samples"
            st.markdown(f"{period}, predictions average **{fmt(abs(bias))} {eu} {direction}** the measurements.")
    if reg:
        metrics = [("Mean absolute error", f"{fmt(values['MAE'])} {eu}", MET_HELP['MAE']),
                   ("Root mean square error", f"{fmt(values['RMSE'])} {eu}", MET_HELP['RMSE']),
                   ("R²", fmt(values['R2']), MET_HELP['R2'])]
    else:
        metrics = [("Accuracy", f"{fmt(values['ACC'] * 100)} %", MET_HELP['ACC']),
                   ("F1 score", fmt(values['F1']), MET_HELP['F1']),
                   ("Mean absolute error", f"{fmt(values['MAE'])} {eu}", MET_HELP['MAE'])]
    tiles(metrics)

    if not simple:
        T = qtabs(['Time series', 'Accuracy', 'Error', 'Scatter', 'Training', 'Features'])
    with panel("Measured and predicted values", icon='show_chart') if simple else T[0]:
        chart, readings = st.columns([5, 3], gap='medium')
        with readings:
            a, b = 0, n
            if n > 500:
                full = st.toggle("Show full test", key=f"{key}|ts|full",
                                 help="Scores and CSV always cover the selected test.")
                if not full:
                    a = st.slider("Start of 500-sample range", 1, n - 499, 1, key=f"{key}|ts|start") - 1
                    b = a + 500
            visible = np.where(np.isfinite(error[a:b]), error[a:b], np.nan)
            if np.isfinite(visible).any():
                peak = a + int(np.nanargmax(np.abs(visible)))
                st.markdown(f"**Largest visible gap**  \n{fmt(abs(error[peak]))} {eu} at {fmt(time[peak])} {tu}")
                st.markdown(f"Measured **{fmt(yT[peak, j])} {unit}**  \nPredicted **{fmt(yP[peak, j])} {unit}**")
            else:
                st.info("No finite values in this range.")
        with chart:
            step = downsample(b - a)
            idx = np.arange(a, b, step)
            if np.isfinite(visible).any():
                idx = np.union1d(idx, [peak])
            fig = go.Figure([line(time[idx], yT[idx, j], "Measured", c='#52514e', width=2),
                             line(time[idx], yP[idx, j], "Predicted", dash='dash')])
            if np.isfinite(visible).any():
                fig.add_shape(type='line', x0=time[peak], x1=time[peak], y0=yT[peak, j], y1=yP[peak, j],
                              line=dict(color=SERIES[1], width=3))
            fig.update_layout(xaxis_title=f"Test time ({tu})", yaxis_title=f"{o} ({unit})" if unit else o,
                              margin=dict(t=68), hovermode='x unified', yaxis_exponentformat='none')
            show(fig, height=340, key=f"{key}|ts")

    if simple:
        return

    with T[1]:
        if len(tests) > 1:
            st.caption(f"Scores averaged across {len(tests)} tests.")
        cols = ['MAE', 'RMSE', 'MAX', 'R2', 'ACC', 'F1'] + (['TECA'] if reg else [])
        tab = scores[cols].copy()
        tab.insert(0, 'Error unit', [_eunit(u) for u in units])
        table(tab, column_config={c: st.column_config.NumberColumn(c, help=MET_HELP.get(c)) for c in cols})
        if len(set(map(_eunit, units))) == 1:
            fig = go.Figure()
            for i, metric in enumerate(['MAE', 'RMSE', 'MAX']):
                fig.add_trace(go.Bar(x=out, y=scores[metric], name=metric, marker_color=SERIES[i]))
            fig.update_layout(barmode='group', yaxis_title=f"Error ({eu})" if eu else "Error", margin=dict(t=68))
            show(fig, key=f"{key}|acc")

    # Error
    with T[2]:
        s = downsample(n)
        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure([line(time[::s], error[::s], 'Prediction error', 1)])
            fig.add_hline(y=0, line_color='#898781')
            fig.update_layout(xaxis_title=f"t ({tu})", yaxis_title=f"error ({_eunit(units[j])})",
                              title="Error over time")
            show(fig, key=f"{key}|er|t")
        with c2:
            fig = go.Figure(go.Histogram(x=error, nbinsx=60, marker_color=SERIES[0]))
            fig.update_layout(xaxis_title=f"error ({_eunit(units[j])})", yaxis_title='samples',
                              title="Distribution of the error")
            show(fig, key=f"{key}|er|h")
        p95 = np.nanpercentile(np.abs(error), 95)
        interpretation(f"95% of the absolute errors are at most {fmt(p95)} {eu}.")

    # Scatter
    with T[3]:
        s = downsample(len(yT), 6000)
        x, yy = yT[::s, j], yP[::s, j]
        lo, hi = float(np.nanmin(x)), float(np.nanmax(x))
        fig = go.Figure([go.Scattergl(x=x, y=yy, mode='markers', name='test samples',
                                      marker=dict(size=4, color=SERIES[0], opacity=0.45)),
                         go.Scatter(x=[lo, hi], y=[lo, hi], mode='lines', name='ŷ = y',
                                    line=dict(color='#52514e', dash='dash'))])
        fig.update_layout(xaxis_title=f"measured {o} ({_unit(units[j])})",
                          yaxis_title=f"predicted {o} ({_unit(units[j])})")
        show(fig, height=440, key=f"{key}|sc")
        top = yT[:, j] >= np.nanpercentile(yT[:, j], 90)
        interpretation(f"For the highest 10% of measured values, the mean signed error is {fmt(np.nanmean(error[top]))} {eu}.")

    # Training
    with T[4]:
        _training(data, key)

    # Features
    with T[5]:
        rk = data.get('rank')
        sc = rk[0] if isinstance(rk, (list, tuple)) and len(rk) else None
        try:
            sc = pd.Series(sc).astype(float) if sc is not None else None
        except (TypeError, ValueError):
            sc = None
        if sc is None or sc.empty or not np.any(np.abs(sc.values) > 0):
            interpretation("No feature ranking in this run — set Parameters › Feature ranking (Par › rank) to 1 to "
                           "rank the inputs by their importance.")
        else:
            sc = sc.sort_values()
            fig = go.Figure(go.Bar(x=sc.values, y=[str(i) for i in sc.index], orientation='h',
                                   marker_color=SERIES[0]))
            fig.update_layout(xaxis_title='importance', yaxis_title='input')
            show(fig, height=max(300, 24 * len(sc) + 100), key=f"{key}|rk")
            interpretation(f"Most important input: {sc.index[-1]}, least important: {sc.index[0]}. Inputs with "
                           f"near-zero importance can be removed (Data › Inputs) to reduce the model size.")


def _training(data, key, standalone=False):
    h = data.get('hist')
    df = None
    if isinstance(h, dict):
        df = h.get('new') if h.get('new') is not None and len(h.get('new')) else h.get('all')
    if df is None or not len(df):
        msg = "This run has no training log."
        st.info(msg) if standalone else interpretation(msg)
        return
    if h.get('new') is None or h['new'].empty:
        st.caption("Stored training history for this model.")
    ep = np.arange(1, len(df) + 1)
    fig = go.Figure()
    for i, c in enumerate([c for c in ('loss', 'val_loss') if c in df]):
        fig.add_trace(line(ep, df[c], {'loss': 'training loss', 'val_loss': 'validation loss'}[c], i, mode='lines+markers'))
    fig.update_layout(xaxis_title='epoch', yaxis_title='loss (normalised)', yaxis_type='log')
    show(fig, key=f"{key}|hist")
    if 'val_loss' in df:
        b = int(df['val_loss'].idxmin())
        interpretation(f"Validation loss reached its minimum of {fmt(df['val_loss'].iloc[b])} at epoch "
                       f"{b + 1} of {len(df)}.")
    else:
        interpretation(f"{len(df)} epochs; final training loss {fmt(df['loss'].iloc[-1])}.")


#######################################################################################################################
# Figures and files
#######################################################################################################################
def gallery(run, key='gal'):
    figs = [(t, b) for t, b in run.get('figs') or []]
    disk, reports, datas = [], [], []
    for f in run.get('folders') or []:
        rf = files.run_files(f)
        disk += rf['figures']
        reports += rf['report']
        datas += rf['data']
    items = figs + [(os.path.splitext(os.path.basename(f))[0].replace('_', ' '), f) for f in disk]
    if not items and not reports and not datas:
        st.info("No figures or files for this run (enable *Plots of PyDTS* on the Setup page).")
        return
    if items:
        st.markdown(f"**Figures of PyDTS** ({len(items)})")
        mode = st.segmented_control("View", ['Grid', 'Single'], default='Grid', key=f"{key}|view",
                                    label_visibility='collapsed')
        if mode == 'Single':
            i = st.selectbox("Figure", range(len(items)), format_func=lambda i: items[i][0], key=f"{key}|one")
            st.image(items[i][1], caption=items[i][0], width='stretch')
        else:
            cols = st.columns(2)
            for i, (n, img) in enumerate(items):
                with cols[i % 2]:
                    st.image(img, caption=n, width='stretch')
    if reports or datas:
        st.markdown("**Files**")
        cols = st.columns(3)
        for i, f in enumerate(reports + datas):
            with cols[i % 3]:
                with open(f, 'rb') as fh:
                    st.download_button(os.path.basename(f), fh.read(), file_name=os.path.basename(f),
                                       icon=':material/download:', key=f"{key}|dl|{f}", width='stretch')


#######################################################################################################################
# Interactive results per mode: mode -> function(data, setup, key)
#######################################################################################################################
RENDER = {0: mode0, 1: mode0, 2: mode0}


#######################################################################################################################
# Run
#######################################################################################################################
def run_view(run, key='res', display=None, simple=False):
    """Interactive results, figures and files, and the log of one run."""
    if run is None:
        st.info("Run the model or open a previous result under **Saved runs**.")
        return
    if run.get('error'):
        st.error(f"The run stopped with an error:\n\n```\n{run['error'][-3000:]}\n```")
    if simple:
        if run.get('error'):
            return
        data = run.get('data')
        if data and (run['mode'] == 0 or data.get('tests')):
            mode0(data, run.get('setup'), key=f"{key}|{run['mode']}", simple=True)
        elif run['mode'] == 0:
            st.info("No predictions were saved with this run.")
        if run['mode'] != 0:
            log = run.get('log') or ''
            best = next((line for line in reversed(log.splitlines())
                         if line.startswith(('INFO: Best trial ', 'INFO: Best grid point'))), None)
            if best:
                st.text(best.removeprefix('INFO: '))
            with st.expander("Search report", expanded=not best):
                st.code(log or 'No search report was saved.', language=None, height=320)
        return
    if display is None:
        display = st
        st.caption(f"Run {run.get('time', '')} · {fmt(run.get('duration', 0))} s")
    view = display.segmented_control("Show", ['Interactive', 'Figures & files', 'Console log'],
                                     default='Interactive', key=f"{key}|v", label_visibility='collapsed') or 'Interactive'
    if view == 'Interactive':
        if run.get('data') is not None:
            try:
                RENDER.get(run['mode'], mode0)(run['data'], run.get('setup'), key=f"{key}|{run['mode']}")
            except Exception as e:
                st.warning(f"Interactive charts not available for this run ({type(e).__name__}: {e}). The figures "
                           f"of PyDTS are shown under 'Figures & files'.")
        else:
            st.info("No interactive data stored for this run — see 'Figures & files'.")
    elif view == 'Figures & files':
        gallery(run, key=f"{key}|g")
    elif view == 'Console log':
        st.code(run.get('log') or '(log not stored for this run)', language=None, height=500)
