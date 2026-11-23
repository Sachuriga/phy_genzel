# phy: interactive visualization and manual spike sorting of large-scale ephys data

[![Install and Test with Pip](https://github.com/cortex-lab/phy/actions/workflows/python-test.yml/badge.svg)](https://github.com/cortex-lab/phy/actions/workflows/python-test.yml)
[![codecov.io](https://img.shields.io/codecov/c/github/cortex-lab/phy.svg)](http://codecov.io/github/cortex-lab/phy)
[![Documentation](https://img.shields.io/badge/docs-Read_the_Docs-blue.svg)](https://phy.readthedocs.io/en/latest/)
[![GitHub release](https://img.shields.io/github/release/cortex-lab/phy.svg)](https://github.com/cortex-lab/phy/releases/latest)
[![PyPI release](https://img.shields.io/pypi/v/phy.svg)](https://pypi.python.org/pypi/phy)

[**phy**](https://github.com/cortex-lab/phy) is an open-source Python library providing a graphical user interface for visualization and manual curation of large-scale electrophysiological data. It is optimized for high-density multielectrode arrays containing hundreds to thousands of recording sites, especially Neuropixels recordings.

> **Current release:** `phy 2.1.0` is a maintenance-focused release that improves installation and GUI reliability on current systems. See the [release notes](https://phy.readthedocs.io/en/latest/release/) for details and compatibility notes.

[![phy 2.1.0 screenshot](https://user-images.githubusercontent.com/1942359/74028054-c284b880-49a9-11ea-8815-1b7e727a8644.png)](https://user-images.githubusercontent.com/1942359/74028054-c284b880-49a9-11ea-8815-1b7e727a8644.png)

## This fork: phy_genzel

This repository is a fork of [cortex-lab/phy](https://github.com/cortex-lab/phy).
Its `feature/bundled-plugin` branch adds the following to the Template GUI:

* **Recluster actions.** Split the selected clusters again using their existing
  PC features, with ISO-SPLIT or a Gaussian mixture. No spike detection is
  re-run. See [Reclustering](#reclustering).
* **Cluster view sorted by id** on every launch, so after you label a cluster,
  phy moves to the next cluster id instead of the next cluster in whatever
  column was last sorted.
* **mua and noise clusters are no longer skipped** by next/previous navigation,
  so every unit is visited in order.
* **Single-key labelling shortcuts**: `g`, `m`, `n`. See the
  [shortcut table](#changed-shortcuts).
* **Live ISI-violation columns.** `num_spikes`, `isi_violations_ratio` and
  `isi_violations_count` are computed from each cluster's current spikes, with
  the same formula as HM_Tracker step r (duplicated spikes ≤ 0.3 ms apart are
  dropped first). A fourth live column, `isi_violations_fraction`, is
  `isi_violations_count / (num_spikes - 1)`: the fraction of ISIs < 1.5 ms. It
  does not depend on the firing rate, so a sparse CA1 pyramidal cell with a
  few violations is not pushed far over a threshold the way it is by the
  ratio. Step r does not write it. The first columns after `id` are
  `isi_violations_ratio`, `isi_violations_fraction` and `isolation_distance`
  (see below).
  A merged or split cluster shows its own value right away;
  `cluster_<metric>.tsv` columns with these names are ignored. The ISI view
  prints the ratio and the violation count. Other step-r columns (`snr`,
  template metrics, `auto_group`, `redundant_with`) need the raw recording,
  so they still update only when step r is re-run.
* **Putative cell types (CellExplorer).** Three live columns follow
  CellExplorer's [standard classification](https://cellexplorer.org/pipeline/cell-type-classification/):
  `trough_to_peak` (ms), `acg_tau_rise` (ms) and `cell_type`. A cluster is a
  `Narrow Interneuron` if its trough-to-peak is ≤ 0.425 ms, a
  `Wide Interneuron` if its trough-to-peak is > 0.425 ms and its
  `acg_tau_rise` is > 6 ms, and a `Pyramidal Cell` otherwise. `cell_type` is
  empty when there is no waveform. The firing rate is not a criterion.
  The waveform metric is computed as in CellExplorer: up to 100 raw spikes
  (CellExplorer uses 600) in 4 ms windows, band-passed 500–8000 Hz, are
  averaged. The trough is searched within ±0.25 ms of the spike time, on the
  channel with the largest peak-to-peak amplitude. The latency to the
  following peak is measured within ±0.8 ms after spline interpolation to at
  least 100 kHz (120 kHz for a 30 kHz recording). Without the raw recording,
  the cluster's main template is used.
  `acg_tau_rise` comes from CellExplorer's triple-exponential fit of the
  0.5–50 ms autocorrelogram (0.5 ms bins, in spikes/s). The cluster view
  computes these columns for every cluster when it opens. On the first
  launch the fit takes about 30 ms per cluster, plus the reading of the raw
  waveforms. The values are then cached in `.phy/memcache` (`--clear-cache`
  recomputes them).
  **View → Add CellTypeView** plots `trough_to_peak` against the firing rate
  `fr`, with the 0.425 ms boundary dashed and the cell types as colours and a
  legend. Change its y axis to `acg_tau_rise` (snippet `:cty acg_tau_rise`)
  to see CellExplorer's classification plane, with the 6 ms boundary.
  Selected clusters are ringed in their selection colour. Every view with
  colour schemes also gets a `cell_type` scheme.
* **Live isolation distance and L-ratio.** With the PC features
  (`pc_features.npy`, which step r exports), `isolation_distance` and
  `l_ratio` are computed in phy as step r does with SpikeInterface's
  `mahalanobis` metric, and replace the `.tsv` columns. A cluster's channels
  are those of its main template's PC features (its sparsity). Its neighbours
  are the clusters whose peak channel (the most negative channel of their
  template) is on these channels. Up to 500 spikes of the cluster and of each
  neighbour are compared on these channels. The isolation distance is the
  squared Mahalanobis distance, with the cluster's covariance, of the n-th
  closest neighbour spike (n = the number of the cluster's spikes used).
  A merged or split cluster gets its own values. The rows of the clusters
  whose neighbours changed are updated too, and an undo restores them. Given
  the same spikes, the values match SpikeInterface's. The 500 spikes are
  drawn at random, but always the same ones for a cluster. Step r draws a
  new random set on every run, so its values change from run to run: by 5%
  (median) and up to 25% on a simulated recording. The values are cached in
  `.phy/memcache`. A cluster with no more
  spikes than features (3 PCs × its channels), or with fewer than 2
  neighbour spikes, is NaN. A merged cluster's channels are those of its
  largest template, whereas step r recomputes them from the merged unit.
  Without `pc_features.npy`, the `cluster_isolation_distance.tsv` column is
  shown as before, and is not live.

### Installing this fork

Straight from GitHub:

```bash
conda create -n phy python=3.13 -y
conda activate phy
pip install "phy[recluster] @ git+https://github.com/Sachuriga/phy_genzel.git@feature/bundled-plugin"
```

Or from a local clone, in editable mode so that `git pull` updates the install:

```bash
git clone -b feature/bundled-plugin https://github.com/Sachuriga/phy_genzel.git
cd phy_genzel
pip install -e ".[recluster]"
```

The `recluster` extra installs scikit-learn and isosplit 0.1.4. Keep the quotes:
zsh otherwise treats the square brackets as a glob pattern. Either command
replaces any phy already installed in the environment.

### Reclustering

The recluster and sort-by-id plugins are both on by default:

```bash
phy template-gui params.py
phy template-gui params.py --no-recluster --no-sort-by-id   # leave both out
```

Select one or more clusters, then:

| Shortcut      | Snippet              | Action                                                                    |
|---------------|----------------------|---------------------------------------------------------------------------|
| `alt+k`       | `:recluster`         | ISO-SPLIT, which chooses the number of subclusters itself                 |
| `shift+alt+k` | `:recluster_n 3`     | Gaussian mixture into a given number of subclusters                       |
| `ctrl+alt+k`  | `:recluster_dip 1.5` | ISO-SPLIT at a given dip threshold (default 2; lower splits more readily) |
| `r`           | `:next_after_split`  | Select the unit that follows, by id, the one that was reclustered or split |

The result is applied as an ordinary split, so `ctrl+z` undoes it. If ISO-SPLIT
finds a single cluster, nothing changes. To split it anyway, lower the dip
threshold or set the number of subclusters. On macOS, `ctrl` is the Cmd key and
`alt` is the Option key.

With the subclusters of a recluster selected, `r` selects the unit whose id follows
the reclustered one: 77 after reclustering 76, or the next id that exists. It does
the same after a split (`k`), and from subclusters you split again or merge. It
only acts on units reclustered or split since the GUI was opened; on any other
selection it does nothing.

If scikit-learn is not installed, the recluster actions are left out without an
error. If the shortcuts do nothing, check the install with
`python -c "import sklearn, isosplit"`.

### Changed shortcuts

| Action                                 | Upstream phy | This fork |
|----------------------------------------|--------------|-----------|
| Move best to good                      | `alt+g`      | `g`       |
| Merge                                  | `g`          | `alt+g`   |
| Move best to noise                     | `alt+n`      | `n`       |
| Move best to mua                       | `alt+m`      | `m`       |
| Correlogram view: toggle normalization | `n`          | `shift+n` |
| Waveform view: toggle mean waveforms   | `m`          | `shift+m` |

Snippets such as `:g` (merge) are unchanged.

## Current status

As of July 2026, `phy 2.1.0` is the current stable release for the 2.x line.

The main goals of this release are:

* dependency and packaging modernization
* replacing a fragile legacy web-based GUI component with a Qt-native implementation
* improving display reliability on modern systems
* incorporating fixes identified during release-candidate testing

Dataset formats are unchanged. Some plugins that relied on internal HTML or web-based GUI components may need updates.

Please report any issues or compatibility regressions on [GitHub issues](https://github.com/cortex-lab/phy/issues).

## Supported workflows

phy currently provides three main entry points:

* **Template GUI**: the main and recommended workflow for datasets sorted with KiloSort and Spyking Circus
* **Kwik GUI**: a legacy workflow for datasets sorted with klusta and klustakwik2
* **Trace GUI**: an experimental raw-data viewer for opening continuous electrophysiology recordings directly

Current testing and maintenance work is focused on modern Linux, macOS, and Windows environments. Linux is still the best-covered platform.

## Installation

Install phy in a fresh Python 3.10+ environment:

```bash
python -m pip install --upgrade pip
pip install phy
```

This installs the GUI runtime dependencies as part of the main package. phy
itself works with numpy 1.x and numpy 2.x; only the legacy Kwik GUI is
constrained, and those constraints live in the `kwik` extra so that they apply
to nobody else.

### Installing from a git checkout

To run phy from this repository rather than from PyPI:

```bash
conda create -n phy python=3.13 -y
conda activate phy

git clone https://github.com/cortex-lab/phy.git
cd phy
pip install -e .
```

`-e` (editable) means `git pull` updates your install with no reinstall step.
Drop the `-e` for a plain copy. To install straight from GitHub without a local
clone:

```bash
pip install "phy @ git+https://github.com/cortex-lab/phy.git"
```

### Kwik GUI dependencies

**The legacy Kwik GUI requires Python 3.10 or 3.11.** It depends on `klusta` and
`klustakwik2`, both unmaintained since 2018, and the `kwik` extra pins
`numpy>=1.23,<1.24` to keep the whole legacy stack on the numpy it was written
against (see below). numpy 1.23 publishes no cp312 wheels, so Python 3.12 and
3.13 are out for the Kwik GUI. Nothing here affects a plain `pip install phy`.

```bash
pip install "phy[kwik]"
```

On macOS and on Apple Silicon there are no `klustakwik2` wheels, and its
`setup.py` imports numpy at build time, so build isolation has to be disabled:

```bash
pip install "cython>=3.0"
pip install --no-build-isolation klustakwik2
pip install "phy[kwik]"
```

The `kwik` extra enforces three constraints, all of them caused by the two legacy
packages rather than by phy:

* `numpy>=1.23,<1.24` — the last numpy the legacy stack was written against. This
  keeps the entire Kwik surface on tested ground and gives one self-contained
  setup, at the cost of Python 3.12+ support. It is deliberately conservative:
  reclustering itself runs on newer numpy, and even numpy 2 works once two
  upstream call sites (`ndarray.tostring()` in `klusta/kwik/h5.py` and
  `klustakwik2/precomputations.py`, removed in numpy 2.0) are updated to
  `.tobytes()`. When those fixes are released upstream the cap can be relaxed.
* `setuptools<81` — `klusta/__init__.py` imports `pkg_resources`, removed in 81.
* `six` — `klusta` declares no dependencies of its own at all.

Under this extra, opening `.kwik` files, curating them, and the GUI's `recluster`
action (`shift+ctrl+K`, which re-runs KlustaKwik2) all work.

Note that `klustakwik2` must also be *compiled* against the numpy major version
it will run under: a later `pip install` that pulls a different numpy into the
environment can break it with
`ImportError: numpy.core.multiarray failed to import`.

## Quick start

Open the Template GUI on a spike sorting output directory containing `params.py`:

```bash
cd path/to/my/spikesorting/output
phy template-gui params.py
```

Other useful commands:

```bash
phy template-describe params.py
phy kwik-gui path/to/file.kwik
phy trace-gui path/to/raw.bin --sample-rate 30000 --dtype int16 --n-channels 384
```

## Available GUIs and commands

### Template GUI

Use the Template GUI for current template-based workflows such as KiloSort and Spyking Circus.

```bash
phy template-gui params.py
```

To inspect a dataset from the terminal without launching the GUI:

```bash
phy template-describe params.py
```

### Kwik GUI

The Kwik GUI is still available for legacy kwik datasets, but it is no longer the primary workflow.

```bash
phy kwik-gui path/to/file.kwik
```

### Trace GUI

The Trace GUI is still experimental and opens raw electrophysiology recordings directly.

```bash
phy trace-gui path/to/raw.bin --sample-rate 30000 --dtype int16 --n-channels 384
```

## Running phy from Python

You can also launch phy from Python or IPython, which can be useful for debugging or profiling:

```python
from phy.apps.template import template_gui

template_gui("params.py")
```

## Developer setup

To work on phy itself in a fresh checkout:

```bash
git clone git@github.com:cortex-lab/phy.git
cd phy
uv sync --dev
```

If you are working on phy together with a local checkout of `phylib`, install that checkout in editable mode:

```bash
git clone git@github.com:cortex-lab/phylib.git
cd phylib
pip install -e . --upgrade
```

## Troubleshooting and docs

* [Documentation](https://phy.readthedocs.io/en/latest/)
* [Release notes](https://phy.readthedocs.io/en/latest/release/)
* [Troubleshooting](https://phy.readthedocs.io/en/latest/troubleshooting/)
* [GitHub issues](https://github.com/cortex-lab/phy/issues)
* [Mailing list](https://groups.google.com/forum/#!forum/phy-users)
* [Code of Conduct](CODE_OF_CONDUCT.md)

## Credits

**phy** is developed and maintained by [Cyrille Rossant](https://cyrille.rossant.net).

* [International Brain Laboratory](https://internationalbrainlab.org)
* [Cortex Lab (UCL)](https://www.ucl.ac.uk/cortexlab/) ([Kenneth Harris](https://www.ucl.ac.uk/biosciences/people/harris-kenneth) and [Matteo Carandini](https://www.carandinilab.net/))

Contributors to the repository are:

* Maxime Beau
* [Alessio Buccino](https://github.com/alejoe91)
* Thad Czuba
* [Michael Economo](https://github.com/mswallac)
* Einsied
* [Cedric Gestes](https://github.com/cgestes)
* Yaroslav Halchenko
* [Max Hunter](https://iris.ucl.ac.uk/iris/browse/profile?upi=MLDHU99)
* [Shabnam Kadir](https://iris.ucl.ac.uk/iris/browse/profile?upi=SKADI56)
* [Zach McKenzie](https://github.com/zm711)
* Sam Minkowicz
* [Christopher Nolan](https://github.com/crnolan)
* [Jesús Peñaloza](https://github.com/jpenalozaa)
* [Luke Shaheen](https://github.com/LukeShaheen)
* [Martin Spacek](http://mspacek.github.io/)
* [Nick Steinmetz](http://www.nicksteinmetz.com/)
* Olivier Winter
* szapp
* ycanerol
