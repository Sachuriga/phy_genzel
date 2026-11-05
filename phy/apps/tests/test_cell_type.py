"""CellExplorer cell-type metrics (cell_type.py) and their live cluster view
columns."""

import numpy as np
from phylib.utils import Bunch

from ..base import CellTypeMixin, TemplateMixin
from ..cell_type import (
    ACG_TAU_RISE_BOUNDARY_MS,
    CELL_TYPE_COLORS,
    CELL_TYPES,
    NARROW_INTERNEURON,
    PYRAMIDAL_CELL,
    TROUGH_TO_PEAK_BOUNDARY_MS,
    WIDE_INTERNEURON,
    acg_tau_rise,
    bandpass_filter,
    classify_cell_type,
    fit_acg,
    narrow_acg,
    trough_to_peak,
    waveform_trough_to_peak,
)
from .test_base import MyController, MyModel

SR = 30000.0


def _wave(t, shift_ms):
    """A trough at t = 0 and a positive bump centered shift_ms later (t in ms)."""
    return -np.exp(-((t / 0.12) ** 2)) + 0.4 * np.exp(-(((t - shift_ms) / 0.25) ** 2))


def _spike(shift_ms, n=120, sr=SR, sign=1.0):
    """_wave() sampled with t = 0 at sample n // 2."""
    return sign * _wave((np.arange(n) - n // 2) / sr * 1000.0, shift_ms)


def _true_trough_to_peak(shift_ms):
    """Trough-to-peak of _wave() on a 0.1 us grid (the bump's tail moves the
    trough and the peak a little)."""
    t = np.arange(-800000, 800000) / 1e6
    w = _wave(t, shift_ms)
    trough = np.argmin(np.where(np.abs(t) <= 0.25, w, np.inf))
    return t[trough + np.argmax(w[trough:])] - t[trough]


# Waveform
# -----------------------------------------------------------------------------


def test_trough_to_peak():
    # 1 / 120 kHz interpolation step, plus the spline's error.
    tol = 1.5 * 1000.0 / 120000
    for shift in (0.3, 0.425, 0.6):
        assert abs(trough_to_peak(_spike(shift), SR, 60) - _true_trough_to_peak(shift)) <= tol
    # A positive spike is flipped first.
    assert abs(trough_to_peak(_spike(0.6, sign=-1), SR, 60) - _true_trough_to_peak(0.6)) <= tol
    # Nothing to measure.
    assert np.isnan(trough_to_peak(np.zeros(120), SR, 60))
    assert np.isnan(trough_to_peak(np.full(120, np.nan), SR, 60))


def test_waveform_trough_to_peak_best_channel():
    # Channel 1 has the largest spike; the spike time is found for a template.
    w = np.c_[0.1 * _spike(0.3), _spike(0.6), np.zeros(120)]
    expected = trough_to_peak(_spike(0.6), SR, 60)
    assert waveform_trough_to_peak(w, SR, spike_index=60, filter=False) == expected
    assert waveform_trough_to_peak(w, SR, filter=False) == expected
    # Filtered as CellExplorer: still a wide spike.
    assert waveform_trough_to_peak(w, SR, spike_index=60) > 0.425


def test_bandpass_filter():
    x = np.random.RandomState(0).randn(120, 2)
    assert bandpass_filter(x, 30000.0).shape == x.shape
    # 8 kHz is above the Nyquist frequency: high-pass only.
    assert bandpass_filter(x, 10000.0).shape == x.shape
    # Too short to filter.
    short = x[:10]
    assert bandpass_filter(short, 30000.0) is short


# Autocorrelogram
# -----------------------------------------------------------------------------


def test_narrow_acg_counts():
    # Spikes 0.5 ms and 1 ms apart, at 30 kHz (0.5 ms = 15 samples).
    acg = narrow_acg([0, 15, 30], SR)
    assert acg.shape == (100,)
    assert acg[0] == 0  # the +0.5 ms bin is set to zero, as in fit_ACG.m
    assert np.isclose(acg[1], 1 / 3 / 0.0005)  # one pair at 1 ms, in spikes/s
    assert np.all(acg[2:] == 0)
    assert np.all(narrow_acg([10], SR) == 0)


def test_narrow_acg_rate():
    # Long lags of a Poisson train are at its firing rate.
    rng = np.random.default_rng(0)
    st = np.cumsum(rng.exponential(1 / 5.0, 20000) + 0.002) * SR
    rate = len(st) / (st[-1] / SR)
    assert abs(narrow_acg(st, SR)[50:].mean() / rate - 1) < 0.1


def _gamma_train(rate, shape, duration, rng):
    st = np.cumsum(rng.gamma(shape, 1 / (rate * shape), int(duration * rate * 1.2)))
    return st[st < duration]


def _bursty_train(duration, rng):
    onsets = np.cumsum(rng.exponential(1.0, int(duration * 1.2)))
    spikes = []
    for t in onsets[onsets < duration]:
        n = rng.integers(1, 5)
        spikes.extend(t + np.r_[0, np.cumsum(rng.uniform(0.004, 0.007, n - 1))])
    return np.sort(spikes)


def test_acg_tau_rise():
    rng = np.random.default_rng(1)
    # Complex-spike bursts: fast rise, as a pyramidal cell.
    assert acg_tau_rise(_bursty_train(1800, rng) * SR, SR) < 6
    # Slowly rising ACG (gamma renewal process): a wide interneuron.
    assert acg_tau_rise(_gamma_train(20, 4, 1800, rng) * SR, SR) > 6
    # No pair of spikes: no fit.
    assert np.isnan(acg_tau_rise([100, 10 * SR], SR))
    assert fit_acg(np.zeros(100)) is None


def test_fit_acg_bounds():
    rng = np.random.default_rng(2)
    fit = fit_acg(narrow_acg(_gamma_train(10, 2, 600, rng) * SR, SR))
    assert 0.1 <= fit['acg_tau_rise'] <= 50
    assert 0 < fit['acg_fit_rsquare'] <= 1


# Classification
# -----------------------------------------------------------------------------


def test_classify_cell_type():
    assert classify_cell_type(0.3, 20.0) == NARROW_INTERNEURON
    assert classify_cell_type(0.425, np.nan) == NARROW_INTERNEURON  # <= 0.425 ms
    assert classify_cell_type(0.426, 6.0) == PYRAMIDAL_CELL  # not > 6 ms
    assert classify_cell_type(0.426, 6.1) == WIDE_INTERNEURON
    assert classify_cell_type(0.8, np.nan) == PYRAMIDAL_CELL  # as in CellExplorer
    assert classify_cell_type(np.nan, 10.0) == ''


def test_cell_type_view_constants():
    # The views package does not import cell_type.py: it repeats its values.
    from phy.cluster.views import celltype

    assert celltype.CellTypeView.trough_to_peak_boundary == TROUGH_TO_PEAK_BOUNDARY_MS
    assert celltype.CellTypeView.acg_tau_rise_boundary == ACG_TAU_RISE_BOUNDARY_MS
    assert [name for name, _ in celltype.LEGEND] == list(CELL_TYPES[1:])
    assert np.allclose([color[:3] for _, color in celltype.LEGEND], CELL_TYPE_COLORS[1:])


# Controller
# -----------------------------------------------------------------------------


class CellTypeController(CellTypeMixin, MyController):
    pass


class CellTypeTemplateController(CellTypeMixin, TemplateMixin, MyController):
    pass


def _controller(tempdir, cls=CellTypeController, model=None):
    return cls(
        dir_path=tempdir,
        config_dir=tempdir / 'config',
        model=model or MyModel(),
        clear_cache=True,
        enable_threading=False,
    )


def test_cell_type_columns(tempdir):
    controller = _controller(tempdir)
    supervisor = controller.supervisor
    cluster_ids = supervisor.clustering.cluster_ids
    for name in ('trough_to_peak', 'acg_tau_rise', 'cell_type'):
        assert name in supervisor.columns
    assert 'CellTypeView' in controller.view_creator

    info = supervisor.get_cluster_info(int(cluster_ids[0]))
    assert np.isfinite(info['trough_to_peak'])
    assert info['cell_type'] in CELL_TYPES[1:]
    assert info['cell_type'] == classify_cell_type(info['trough_to_peak'], info['acg_tau_rise'])

    # The columns use the memcached methods.
    calls = []
    get_waveform = controller._get_cell_type_waveform
    controller._get_cell_type_waveform = lambda c: calls.append(c) or get_waveform(c)
    c = int(cluster_ids[1])
    supervisor.get_cluster_info(c)
    supervisor.get_cluster_info(c)
    assert calls == [c]

    # A merged cluster gets the values of its own spikes.
    up = supervisor.merge([int(cluster_ids[0]), int(cluster_ids[1])])
    merged = up.added[0]
    spike_ids = supervisor.clustering.spikes_per_cluster[merged]
    expected = acg_tau_rise(
        controller.model.spike_samples[spike_ids], controller.model.sample_rate
    )
    assert supervisor.get_cluster_info(merged)['acg_tau_rise'] == expected
    controller.close()


def test_cell_type_template_fallback(tempdir):
    # Without raw data, the trough-to-peak comes from the cluster's template.
    model = MyModel()
    model.traces = None
    sr = model.sample_rate
    template = np.c_[_spike(0.6, n=100, sr=sr), 0.5 * _spike(0.3, n=100, sr=sr)]
    model.get_template = lambda template_id: Bunch(template=template, channel_ids=[0, 1])
    controller = _controller(tempdir, CellTypeTemplateController, model)
    c = int(controller.supervisor.clustering.cluster_ids[0])
    expected = waveform_trough_to_peak(template, sr)
    assert np.isfinite(expected)
    assert controller.get_trough_to_peak(c) == expected
    controller.close()


def test_cell_type_without_waveforms(tempdir):
    model = MyModel()
    model.traces = None
    controller = _controller(tempdir, model=model)
    c = int(controller.supervisor.clustering.cluster_ids[0])
    assert np.isnan(controller.get_trough_to_peak(c))
    assert controller.get_cell_type(c) == ''
    controller.close()
