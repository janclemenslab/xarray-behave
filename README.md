# xarray-behave

Create a Python environment with Conda and install xarray-behave with uv.

```shell
conda create -n xb -c conda-forge python=3.14 uv
conda activate xb
uv pip install xarray-behave==0.38.0a6
```

Existing zipped Zarr datasets still open. Dataset exports use Zarr format 2 for compatibility with older readers.

See `demo.ipynb` for usage examples.

## GUI configuration

The GUI saves reusable state to `~/.das.yaml` when it closes cleanly. This
includes the window and panel layout, display and annotation options, audio and
threshold settings, event-type presets, and the last reusable load-dialog
choices. Source-specific values such as file paths, HDF5 dataset names, inferred
sample rates, and pixel calibration are deliberately not saved.

Configuration is applied in this order, with later values taking precedence:

1. Built-in defaults.
2. `~/.das.yaml`.
3. `.das.yaml` in a directory source, or beside a file or `.zarr` source.
4. A file supplied with `--config`.
5. Explicit command-line options and edits made in the load dialog.

For example:

```shell
python -m xarray_behave.gui.app recording.wav --config lab-profile.yaml
```

Use **File > Save Configuration As...** to create a local or shared profile.
Configuration files are versioned YAML mappings. A minimal profile is:

```yaml
version: 1
window:
  panels:
    sidebar: true
    timeline: true
    event_table: true
viewer:
  spectrogram:
    colormap: magma
    compression: 3
  audio:
    waveform_all: true
    playback_all: false
event_types:
  - name: pulse
    fixed_duration: true
    duration_seconds: 0.01
    duration_editable: false
    color_hex: "#ffd166"
    visible: true
    editable: true
```
