"""Model and signal selection for an ordinary PyDTS prediction."""

from pathlib import Path

import streamlit as st

from gui import adapter as A
from gui.core import data, forms, style
from gui.core.viz_inputs import dur
from gui.views.project import run_field


def _parameter(section, var):
    field = next(p for p in forms.schema()[section] if p['var'] == var)
    forms.param(section, field)


def _dataset(dat, var, names, label):
    current = str(dat.get(var) or '')
    options = names if current in names else [current, *names]
    dat[var] = st.selectbox(label, options, index=options.index(current), key=f'p|predict|{var}')


def _channels(dat, var, columns, label):
    selected = [str(x) for x in A.to_list(dat.get(var))]
    available = [str(x) for x in columns if x not in (None, '', 'time', 'id')]
    options = list(dict.fromkeys(available + selected))
    values = st.multiselect(label, options, default=selected, placeholder=f"All {len(available)} channels",
                            key=f'p|predict|{var}', help="Leave empty to use every channel. Stored weights require the same channels "
                                 "in the same order used for training.")
    if values != selected:
        dat[var] = ', '.join(values) or None
    return [x for x in values if x not in available]


def _signals(cfg, mode):
    dat, exp = cfg['Dat'], cfg['Exp']
    training = mode == 1 or exp['train']
    testing = mode != 1 and exp['test']
    with style.panel("Data and targets", icon='show_chart'):
        files, signals = st.columns([2, 3], gap='medium')
        with st.expander("Data split and sampling", icon=':material/tune:'):
            split, rate = st.columns(2)
            with split:
                _parameter('Exp', 'method')
            with rate:
                _parameter('Dat', 'fs')
            if exp['method'] == 1:
                _parameter('Exp', 'kfold')
            for var in ('rT', 'rV', 'idV'):
                field = next(p for p in forms.schema()['Dat'] if p['var'] == var)
                if forms.is_active('Dat', field, cfg):
                    forms.param('Dat', field)
        transfer = exp['method'] == 2
        with files:
            _parameter('Dat', 'type')
            names = data.datasets(dat['type'])
            train = [str(x) for x in A.to_list(dat.get('train'))]
            choices = list(dict.fromkeys(names + train))
            selected = st.multiselect("Training datasets", choices, default=train, key='p|predict|train',
                                      help="PyDTS uses the first training dataset to scale the test signals.")
            if selected != train:
                dat['train'] = ', '.join(selected)
            if transfer and training:
                _dataset(dat, 'val', names, "Validation dataset")
            if transfer and testing:
                _dataset(dat, 'test', names, "Test dataset")
            if exp['method'] == 3:
                _parameter('Dat', 'idT')
        if not selected:
            return "Choose a training dataset for scaling."
        source = dat['test'] if transfer and testing else selected[0]
        required = [source, selected[0]]
        if transfer and training:
            required.extend([dat['val'], *selected])
        for name in required:
            if name not in names:
                return f"Check the dataset name. PyDTS could not find {name}.{dat['type']} in data/."
        with signals:
            try:
                inputs, outputs, rows = data.channels(source, dat['type'])
            except Exception as error:
                return f"Could not read {source}. {error}"
            missing = _channels(dat, 'out', outputs, "Outputs to predict")
            missing += _channels(dat, 'inp', inputs, "Input signals")
            if missing:
                return f"Remove {', '.join(missing)} or choose a dataset that includes these channels."
            if rows is not None:
                st.caption(f"{source} · {rows:,} output samples")
    return None


def editor(cfg, mode=0):
    """Edit the shared configuration and return any problem that prevents a run."""
    exp, par, dat = cfg['Exp'], cfg['Par'], cfg['Dat']
    tuning, grid = mode == 1, mode == 2
    title = ("Training and inference", "Model search", "Window search")[mode]
    with style.panel(title, icon='model_training'):
        source, model, name = st.columns(3)
        with source:
            if tuning:
                _parameter('Par', 'solver')
            else:
                run_field(cfg, 'train', 'select:0|1', 'Weights')
        with model:
            _parameter('Par', 'model')
        with name:
            run_field(cfg, 'name', 'text', 'Run name', 'PyDTS looks up stored weights by model and run name.')
        if grid:
            windows = par.get('optPara1', range(300, 2401, 300))
            rates = par.get('optPara2', [dat['fs']])
            st.caption(f"Window lengths in samples · {', '.join(map(str, windows))}")
            st.caption(f"Sampling frequencies in Hz · {', '.join(map(str, rates))}")
        if tuning and par['solver'] == 'DL':
            trials, epochs, batch = st.columns(3)
            with trials:
                count = st.number_input("Trials", min_value=1, value=cfg['Mdl'].get('trials', 30), key='p|tune|trials')
                if count != cfg['Mdl'].get('trials', 30):
                    cfg['Mdl']['trials'] = count
            with epochs:
                _parameter('Mdl', 'epoch')
            with batch:
                _parameter('Mdl', 'batch')
        with st.expander("More settings", icon=':material/tune:'):
            task, solver, testing = st.columns(3)
            with task:
                _parameter('Par', 'method')
            if not tuning:
                with solver:
                    _parameter('Par', 'solver')
                with testing:
                    run_field(cfg, 'test', 'select:0|1', 'Testing')
            if not grid and par['frame'] == 1:
                length, overlap, span = st.columns(3, vertical_alignment='bottom')
                with length:
                    _parameter('Par', 'window')
                with overlap:
                    _parameter('Par', 'overlap')

            if not tuning and exp['train'] and par['solver'] in ('DL', 'CL', 'SF'):
                for col, var in zip(st.columns(3), ('epoch', 'batch', 'lr')):
                    with col:
                        _parameter('Mdl', var)
    problem = _signals(cfg, mode)
    if problem:
        return problem
    if tuning and par['solver'] not in ('DL', 'ML'):
        return "Choose a deep learning or machine learning solver for hyperparameter search."
    if not tuning and not exp['train'] and not exp['test']:
        return "Enable testing or choose to train a model."
    if not dat['fs'] or dat['fs'] <= 0:
        return "Set a positive sampling frequency."
    if grid:
        if not exp['train']:
            st.caption("Loading weights requires a stored model for each grid point. Select training for a new grid.")
        return None
    if par['frame'] == 1:
        with span:
            st.html(f'<div class="derived">Window duration · {dur(par["window"] / dat["fs"])}</div>')
    if par['frame'] == 1 and (par['window'] <= 0 or ((tuning or exp['train']) and par['overlap'] >= par['window'])):
        return "Use a positive window length and an overlap shorter than the window."
    if not tuning and not exp['train'] and par['solver'] in ('DL', 'CL') and exp['method'] != 1:
        if not (Path(A.ROOT) / A.model_dir(cfg) / 'model.pt').is_file():
            return f"No stored {par['model']} weights for “{exp['name']}”. Check the run name or choose training."
    return None
