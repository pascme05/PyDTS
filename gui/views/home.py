"""Prediction examples using the distributed datasets and trained models."""

from base64 import b64encode
from html import escape
from pathlib import Path

import streamlit as st

from gui.core import config, forms, tutorials
from gui.core.style import page_head
from gui.views.registry import PAGES


ASSETS = Path(__file__).resolve().parents[1] / 'assets'
EXAMPLES = [
    ('default', 'generation', 'Solar and wind power',
     'Estimate generation from wind speed, irradiance and temperature.'),
    ('t2_forecast', 'city', 'Electricity demand',
     'Forecast city load four hours ahead using the previous day of readings.'),
    ('t3_temperature', 'motor', 'Motor temperature',
     'Estimate the temperature of the winding, tooth, yoke and rotor magnet.'),
    ('t1_denoise', 'house', 'Appliance power',
     'Separate the power used by three appliances from a single household meter.'),
    ('t5_degradation', 'battery', 'Battery capacity',
     'Track how much charge a cell holds as it ages over successive cycles.'),
    ('t6_crossdomain', 'vehicle', 'Vehicle current',
     'Predict DC current from speed, torque, voltage and ambient temperature.'),
]


def _load(example):
    if example == 'default':
        forms.set_config(config.default_config(), 'default')
        st.session_state.pop('tutorial', None)
    else:
        forms.set_config(tutorials.load(example), f'tutorials/{example}')
        st.session_state.tutorial = example
    st.session_state['goto|0'] = 'Run'


def page():
    page_head("What do you want to predict?", "Each example pairs a dataset with a trained model. Loading one replaces your active settings.")
    st.page_link(PAGES[0], label=f"Use current settings · {st.session_state.cfg_name}", icon=':material/arrow_forward:')
    with st.container(key='workflow-cards'):
        for example, image, target, description in EXAMPLES:
            cfg = config.default_config() if example == 'default' else tutorials.load(example)
            par = cfg['Par']
            with st.container(key=f'workflow-card-{image}'):
                art = b64encode((ASSETS / f'{image}.svg').read_bytes()).decode('ascii')
                st.html(f'<div class="workflow-art"><img alt="" src="data:image/svg+xml;base64,{art}"></div>'
                        f'<div class="workflow-copy"><p class="workflow-category">{escape(par["model"])} · '
                        f'{par["window"]:,} samples per window</p>'
                        f'<h2>{escape(target)}</h2><p>{escape(description)}</p></div>')
                if st.button("Load example →", key=f'example-{example}', type='tertiary',
                             help=f"Replace the current settings with the {target.lower()} example.",
                             on_click=_load, args=(example,)):
                    st.switch_page(PAGES[0])
    if 'tutorials' in PAGES:
        st.page_link(PAGES['tutorials'], label="Follow a tutorial", icon=':material/school:')
