"""Illustrated overview of a method. The window explorer never edits the run configuration."""

from base64 import b64encode
from html import escape
from math import sin, pi

import streamlit as st

from gui import adapter as A
from gui.core import style
from gui.core.viz_inputs import dur


def _image(svg, alt=''):
    svg = svg.replace('<svg ', '<svg xmlns="http://www.w3.org/2000/svg" ', 1)
    encoded = b64encode(svg.encode()).decode('ascii')
    return f'<img src="data:image/svg+xml;base64,{encoded}" alt="{escape(alt)}">'


def _trace(phase=0):
    return ' '.join(f'{x},{55 - 21 * sin(x / 23 + phase) - 9 * sin(x / 8 + phase):.1f}'
                    for x in range(10, 192, 2))


def _diagram(step):
    trace = f'<polyline points="{_trace()}" stroke="#2368c2" stroke-width="2.5"/>'
    if step == 1:
        drawing = ''.join(f'<path d="M12 {y}h176" stroke="#d9e4f3"/>' for y in (25, 55, 85))
        drawing += trace + f'<polyline points="{_trace(pi / 2)}" stroke="#bf7038" stroke-width="2"/>'
    elif step == 2:
        drawing = '<rect x="76" y="12" width="76" height="85" rx="4" fill="#dceafb" stroke="#2368c2"/>'
        drawing += ''.join(f'<path d="M{x} 18v74" stroke="#abc5db"/>' for x in range(87, 152, 11)) + trace
    elif step == 3:
        layers = [(31, [28, 55, 82]), (100, [16, 42, 68, 94]), (169, [37, 73])]
        drawing = ''.join(f'<path d="M{x} {a}L{u} {b}" stroke="#91a8bd"/>'
                          for (x, left), (u, right) in zip(layers, layers[1:]) for a in left for b in right)
        drawing += ''.join(f'<circle cx="{x}" cy="{y}" r="8" fill="{colour}"/>'
                           for (x, ys), colour in zip(layers, ('#8fb1d3', '#92b7ac', '#e4aa80')) for y in ys)
    else:
        drawing = '<path d="M10 10v87h181" stroke="#a8bacd"/>'
        drawing += f'<polyline points="{_trace(.38)}" stroke="#52514e" stroke-width="2.5"/>'
        drawing += trace.replace('polyline', 'polyline stroke-dasharray="6 4"')
    return _image(f'<svg viewBox="0 0 200 110" fill="none" stroke="#455d76" aria-hidden="true">{drawing}</svg>')


def _steps(m, cfg):
    par, exp, dat = cfg['Par'], cfg['Exp'], cfg['Dat']
    sources = 'the selected signals' if A.to_list(dat.get('inp')) else 'all input channels'
    outputs = list(map(str, A.to_list(dat.get('out'))))
    targets = ' and '.join(outputs) if len(outputs) == 2 else ', '.join(outputs) or 'all output channels'
    window = f"Group {par['window']:,} consecutive samples into each input window." if par['frame'] else (
        "Pass the input sequence to the model without framing.")
    model = f"Train {par['model']} on the selected data." if exp['train'] else f"Load the saved {par['model']} weights."
    last = ("Check predictions", "Compare estimates with measurements on the test data.")
    if m == 1:
        model = f"Try different settings for {par['model']} using the training data."
        last = ("Choose settings", "Use validation scores to identify the best settings.")
    elif m == 2:
        window = "Build a set of windows for each length and sampling frequency."
        model = f"Evaluate {par['model']} at each point in the grid."
        last = ("Compare scores", "Find the window and sampling frequency with the best score.")
    elif not exp['test']:
        last = ("Review training", "Compare training and validation loss over the epochs.")
    return [("Choose signals", f"Use {sources} to estimate {targets}."),
            ("Prepare samples", window), ("Apply the model" if not m else "Compare models", model), last]


def view(m, cfg):
    title = ["How a prediction works", "How the model settings are chosen", "How the window grid works"][m]
    with style.panel(title, icon='account_tree'):
        cards = []
        for i, (heading, text) in enumerate(_steps(m, cfg), 1):
            cards.append(f'<div class="concept-step">{_diagram(i)}'
                         f'<h3><span>{i}</span>{escape(heading)}</h3><p>{escape(text)}</p></div>')
        st.html(f'<div class="concept-steps">{"".join(cards)}</div>')

    fs = cfg['Dat'].get('fs')
    if not fs or fs <= 0 or not cfg['Par'].get('frame'):
        return
    window = max(1, int(cfg['Par']['window']))
    with style.panel("How much history does the model see?",
                     "Move the slider to explore an example signal. Your model settings stay unchanged.", icon='history'):
        controls, chart = st.columns([2, 3], gap='large', vertical_alignment='center')
        with controls:
            count = st.slider("Samples per window", 1, 2 * window, window, key=f"demo|{m}|{window}")
            st.html(f'<div class="derived">Window duration · {dur(count / fs)} at {fs:.4g} Hz</div>')
        with chart:
            start = 590 - 560 * count / (2 * window)
            points = ' '.join(f'{x},{80 - 36*sin(x/40) - 17*sin(x/14) - 6*sin(x/5):.1f}' for x in range(30, 591, 2))
            svg = ('<svg viewBox="0 0 615 175" font-family="sans-serif">'
                    f'<rect x="{start}" y="7" width="{590-start}" height="136" fill="#e8f1fc"/>'
                    '<path d="M30 7V143H590 M30 75H590" stroke="#d9e4f3" fill="none"/>'
                    f'<polyline points="{points}" stroke="#a7b3bf" fill="none" stroke-width="2.5"/>'
                    f'<clipPath id="window"><rect x="{start}" width="{590-start}" height="143"/></clipPath>'
                    f'<polyline points="{points}" clip-path="url(#window)" stroke="#2368c2" fill="none" stroke-width="3"/>'
                    f'<path d="M{start} 7V143" stroke="#2368c2" stroke-dasharray="4 4"/>'
                    '<g fill="#55565f" font-size="16"><text x="30" y="167">Earlier samples</text>'
                    '<text x="590" y="167" text-anchor="end">Latest sample</text></g></svg>')
            image = _image(svg, f"The blue line covers the last {count} samples of the example signal.")
            st.html(f'<div class="concept-chart">{image}</div>')
