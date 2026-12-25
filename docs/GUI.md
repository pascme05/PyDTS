# PyDTS GUI — User Guide

The PyDTS GUI is a local web application (Streamlit) around the unchanged toolkit: all parameters of `start.py` and
`mdlPara.py` are edited in the browser and stored as JSON, PyDTS runs in the same process exactly as from
`start.py`, and its predictions are shown as interactive charts. The GUI runs on your own machine only
(`http://localhost:8501`); no data leave it.

## 1. Installation and start

The GUI needs Streamlit, Plotly and graphviz in the PyDTS environment (numpy stays pinned to the toolkit's version):

```
venv\Scripts\python -m pip install -r gui/requirements.txt
venv\Scripts\python start_gui.py                      # opens http://localhost:8501
```

Stop the GUI with `Ctrl+C`. Server settings (port, localhost only, theme) are in `.streamlit/config.toml`.
The first run of a session takes a few seconds longer: PyTorch is imported then. With *Device* set to GPU the networks
train on the first CUDA GPU (install the CUDA build of PyTorch, see the README).

## 2. Layout

| Area | Content |
|---|---|
| **Start** | Six examples with pretrained models and a shortcut to your current settings |
| **Sidebar** | Configuration manager, focus and expert modes, recent session runs |
| **Model prediction** | Explore the concept, select your inputs and compare predictions with measurements |
| **Project setup** | Set the run name, weights, testing, plots, saving and experiment parameters |
| **Input data** | Inspect datasets, signals, training and test splits, and correlations |
| **Optimisation** | Tune hyperparameters or compare a grid of window lengths and sampling frequencies |
| **Theory & Tools** | *Temperature prediction* (window and EWMA design calculator, window vs features, thermal background) and *Neural networks* (DNN, CNN, LSTM, attention, PINN, data and training on thermal examples) |
| **Saved runs** | GUI runs from `results/gui/` and script outputs from `results/` |
| **Help** | Tutorials, this guide and the parameter reference |

With **Expert mode** off, each method has three tabs.

1. **Concept** illustrates the method. The slider changes the example signal window without editing your configuration.
2. **Inputs** lets you select the model, datasets and channels and run the method. Loading an example opens this tab.
3. **Results** shows predictions and scores or the optimisation report. Successful runs open this tab automatically.

Turn on **Expert mode** for the workflow diagram, parameters, dataset inspection, theory, detailed plots and logs.
Both views use the same settings and results. **Focus mode** controls extra tables, chart explanations and footnotes.

## 3. Configurations

PyDTS has no config workbook: its parameters are set in `start.py` (`setupExp`, `setupDat`, `setupPar`) and
`mdlPara.py` (`setupMdl`). `python gui/build_config.py` reads both scripts and writes

- `config/default.xlsx` — the parameter table (sheets Exp, Dat, Par, Mdl with Name | Category | Description | Variable |
  Value | Unit), the source of the forms,
- `gui/schema.json` and `config/default.json` — schema and default configuration of the GUI,
- `config/<script>.json` — ready-to-load configurations of every setup in `setup/tutorial`, `setup/lecture` and
  `setup/journal` (e.g. *Tutorial_3* = motor temperatures).

Regenerate the schema when adding parameters. In *Inputs*, select datasets and channels from the lists.
In Expert mode under *Parameters*, enter lists as comma-separated values. Use *Configuration* in the sidebar to save, load or export settings.

## 4. Making a prediction

Choose **Use current settings** on Start or open **Model prediction** in the sidebar. **Load example** replaces
the active settings with the selected example. Save any edits you want to keep first.

In **Inputs** (**Predict** in Expert mode), choose **Load stored weights** to use an existing model. PyDTS looks up neural network weights
in `mdl/mdl_<model>_<name>/model.pt`. Keep the channel order and window length used for training.
To fit a model, select **Train or continue training**. Use a new run name for a separate model.

Review the data split and target channels, then select **Predict** or **Train and predict**.
Each GUI run is stored in `results/gui/<name>_<time>/` and can be reopened in **Saved runs**.

**Data split.** Training, validation and test data never overlap. The validation data (early stopping, learning-rate
reduction) are the last share *rV* of the training data; with the ID split they are the last share *rV* of each
validation ID (or of every training ID if the validation IDs are empty or test IDs), so every non-test ID is trained on. The normalisation values come from
training + validation data, never from the test data. With shuffling, one fixed random order (seed 42) is used, so
inputs and outputs stay paired and training and testing see disjoint samples. The stored model is the epoch with the
lowest validation loss.

**Results** opens with measured and predicted values. Choose an output and, when available, a test fold.
The chart initially shows up to 500 samples. Move the slider to inspect a different interval or select **Show full test**.
Scores cover the entire selected test. **Export CSV** downloads the available series with signed errors.
In Expert mode, **Accuracy** compares all outputs and averages scores across folds. Use **Error**, **Scatter**, **Training** and
**Features** for diagnostics. Matplotlib plots appear under **Figures & files**.

## 5. Theory

In Expert mode, *Theory* explains the configured model, with explorers that start from the configuration:

| Tab | Content |
|---|---|
| Overview | The chain datasets → normalisation → windows → model → back-scaling → errors |
| Data & windows | Window span T_W = W / f_s against the memory τ of the output, estimated from the autocorrelation of the first training dataset |
| Network | The PyTorch network of `src/model/models.py` for the current window (layers, shapes, weights per training window) |
| Training | Loss, Adam, early stopping, learning-rate reduction; the stored training log of the model |
| Errors | `performance()` of PyDTS on an adjustable example (bias, lag, noise, gain) |

The **Theory & Tools** pages are self-contained: *Temperature prediction › Design calculator* turns thermal time
constants and the sampling frequency into a window length and EWMA spans and can write them into the configuration.

## 6. Tutorials

Help › Tutorials loads a tutorial configuration (based on `setup/tutorial/*.py`) and opens its mode. Tutorial 3
(motor temperatures, DNN) and its CNN variant include the results of real runs to compare with.

## 7. Troubleshooting

| Problem | Remedy |
|---|---|
| Port 8501 in use | Stop the other instance or change `server.port` in `.streamlit/config.toml` |
| Changes in the code are not visible | Restart `start_gui.py` |
| "Could not load weights" / model not found | *Load stored weights* needs `mdl/mdl_<model>_<name>`; train once or use the name of a stored model |
| A config from an older version misses parameters | Missing parameters are filled with the defaults on loading |
| Training runs on the CPU although Device is set to GPU | The CPU build of PyTorch is installed — install the CUDA build (README) |
| "Stored model … was built for other settings" | Window, inputs or outputs changed since training: retrain or change the name |
