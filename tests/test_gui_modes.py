"""Navigation checks for installations with the optional Streamlit GUI."""

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest


def _method(mode):
    # Exercise the production page without a browser, training, or access to saved runs.
    app = AppTest.from_string(f"""
import streamlit as st
from gui.views.mode import make_page

st.session_state.setdefault("runs", {{}})
st.toggle("Expert mode", key="expert")
make_page({mode})()
""", default_timeout=30).run()
    assert not app.exception
    return app


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_three_steps_and_expert_switch(mode):
    app = _method(mode)
    steps = ["1 · Concept", "2 · Inputs", "3 · Results"]
    assert app.segmented_control[0].options == steps
    assert app.segmented_control[0].value == "Concept"
    window = app.session_state.cfg["Par"]["window"]
    app.slider[0].set_value(window + 1).run()
    assert app.session_state.cfg["Par"]["window"] == window

    app.button(key=f"to-inputs|{mode}").click().run()
    assert app.segmented_control[0].value == "Inputs"
    app.text_input(key="g|name").set_value("Edited name").run()
    app.toggle(key="expert").set_value(True).run()
    assert "Parameters" in app.segmented_control[0].options
    assert app.segmented_control[0].value == "Run"
    app.toggle(key="expert").set_value(False).run()
    assert not app.exception
    assert app.segmented_control[0].options == steps
    assert app.text_input(key="g|name").value == "Edited name"


def test_simple_results_keep_selected_output_across_views(monkeypatch):
    import numpy as np
    from gui.core import files

    monkeypatch.setattr(files, "list_runs", lambda *args, **kwargs: [])
    app = _method(0)
    signal = np.arange(20).reshape(10, 2)
    test = {"yTrue": signal, "yPred": signal + 1, "result": np.ones((2, 9))}
    app.session_state.runs[0] = {
        "mode": 0, "time": "12:00", "duration": 1, "setup": app.session_state.cfg,
        "data": {"tests": [test], "out": ["Solar", "Wind"], "units": ["MW", "MW"]},
    }
    app.segmented_control[0].set_value("Results").run()
    assert not app.exception
    assert len(app.segmented_control) == 1 and not app.tabs
    assert len(app.metric) == 3 and len(app.get("plotly_chart")) == 1
    app.selectbox(key="res|0|0|ts|o").select("Wind").run()
    app.toggle(key="expert").set_value(True).run()
    assert len(app.tabs) == 6
    app.toggle(key="expert").set_value(False).run()
    assert not app.exception
    assert app.segmented_control[0].value == "Results"
    assert app.selectbox(key="res|0|0|ts|o").value == "Wind"
    assert not app.tabs
