"""Test the cell type view."""

import numpy as np
from phylib.utils import Bunch, connect, emit

from phy.plot.tests import mouse_click

from ..celltype import CellTypeView
from . import _stop_and_close

_TYPES = ('', 'Narrow Interneuron', 'Wide Interneuron', 'Pyramidal Cell')
_COLORS = np.array([[0.5, 0.5, 0.5], [0.2, 0.5, 1.0], [0.1, 0.8, 0.8], [1.0, 0.3, 0.3]])


def _cluster_info(cluster_id):
    rng = np.random.RandomState(cluster_id)
    t2p = rng.uniform(0.2, 0.9)
    tau = rng.uniform(0.5, 12.0)
    if t2p <= 0.425:
        cell_type = _TYPES[1]
    elif tau > 6:
        cell_type = _TYPES[2]
    else:
        cell_type = _TYPES[3]
    if cluster_id % 10 == 0:  # no waveform
        t2p, cell_type = np.nan, ''
    return Bunch(
        trough_to_peak=t2p,
        fr=rng.lognormal(0.5, 1.0),
        acg_tau_rise=tau,
        n_spikes=rng.randint(100, 10000),
        cell_type=cell_type,
    )


def test_cell_type_view(qtbot, tempdir, gui):
    cluster_ids = np.arange(1, 200)

    class Supervisor:
        pass

    s = Supervisor()

    v = CellTypeView(cluster_info=_cluster_info, cluster_ids=cluster_ids)
    v.add_color_scheme(
        lambda cluster_id: _TYPES.index(_cluster_info(cluster_id).cell_type),
        name='cell_type',
        colormap=_COLORS,
        categorical=True,
        cluster_ids=cluster_ids,
    )
    v.color_scheme = 'cell_type'
    v.show()
    with qtbot.waitExposed(v.canvas):
        v.plot()
    v.attach(gui)

    @connect(sender=v)
    def on_request_select(sender, cluster_ids):
        v.on_select(sender, cluster_ids)

    # Clusters with no trough-to-peak are not plotted; the x range includes the
    # 0.425 ms boundary.
    assert not np.isin(v.all_cluster_ids, cluster_ids[cluster_ids % 10 == 0]).any()
    assert len(v.all_cluster_ids) == len(v.marker_positions) == len(v.marker_colors)
    x0, _, x1, _ = v.data_bounds
    assert x0 < 0.425 < x1
    assert v.boundary_visual.n_vertices == 2 * v._n_dashes  # one dashed line
    expected = dict.fromkeys(_TYPES[1:], 0)
    for c in v.all_cluster_ids:
        expected[_cluster_info(c).cell_type] += 1
    assert v.cell_type_counts == expected
    assert 'pyramidal cell' in v.status

    # Selection rings, in the selection order.
    v.on_select(s, [int(cluster_ids[3]), int(cluster_ids[10]), int(cluster_ids[9])])
    assert v.select_visual.n_vertices == 2  # cluster 10 is not plotted
    assert not v.select_visual._hidden
    v.on_select(s, [int(cluster_ids[9])])  # cluster 10 only
    assert v.select_visual._hidden

    # The classification plane: the 6 ms acg_tau_rise boundary is drawn too.
    v.set_y_axis('acg_tau_rise')
    assert v.boundary_visual.n_vertices == 4 * v._n_dashes
    v.set_x_axis('n_spikes')
    assert v.boundary_visual._hidden
    v.set_x_axis('trough_to_peak')
    v.set_y_axis('fr')

    # The legend is only shown with the cell_type color scheme.
    v.next_color_scheme()
    assert v.color_scheme != 'cell_type'
    assert v.legend_visual._hidden
    v.color_scheme = 'cell_type'
    assert not v.legend_visual._hidden

    # Clustering update.
    up = Bunch(all_cluster_ids=cluster_ids[::3])
    emit('cluster', s, up)
    assert set(v.all_cluster_ids) <= set(cluster_ids[::3])

    v.increase_marker_size()

    # Click selects the closest plotted cluster.
    w, h = v.canvas.get_size()
    mouse_click(qtbot, v.canvas, (w / 2, h / 2))

    _stop_and_close(qtbot, v)
