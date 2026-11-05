"""Cell type view: trough-to-peak against firing rate of every cluster, with
CellExplorer's putative cell types (see phy/apps/cell_type.py)."""

# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------

import logging

import numpy as np

from phy.plot.visuals import LineVisual, ScatterVisual, TextVisual
from phy.utils.color import selected_cluster_color

from .cluscatter import ClusterScatterView

logger = logging.getLogger(__name__)

# Legend order and colors: CELL_TYPES[1:] and CELL_TYPE_COLORS[1:] of
# phy/apps/cell_type.py, which the views package does not import
# (test_cell_type.py checks that they match).
LEGEND = (
    ('Narrow Interneuron', (0.25, 0.55, 1.00, 1.0)),
    ('Wide Interneuron', (0.15, 0.85, 0.80, 1.0)),
    ('Pyramidal Cell', (1.00, 0.35, 0.30, 1.0)),
)

_AXIS_LABELS = {
    'trough_to_peak': 'trough-to-peak (ms)',
    'fr': 'firing rate (Hz)',
    'acg_tau_rise': 'ACG tau rise (ms)',
}


# -----------------------------------------------------------------------------
# Cell type view
# -----------------------------------------------------------------------------


class CellTypeView(ClusterScatterView):
    """One marker per cluster at its trough-to-peak latency (x) and firing rate
    (y), colored by CellExplorer's putative cell type (`cell_type` color scheme).

    The dashed line is the 0.425 ms trough-to-peak boundary: narrow
    interneurons are on its left. With `acg_tau_rise` on the y axis, the
    horizontal line at 6 ms separates the wide interneurons (above) from the
    pyramidal cells. Selected clusters get a ring of their selection color.
    Clusters with no trough-to-peak are not shown. The axes can be changed as
    in the cluster scatter view.

    """

    x_axis = 'trough_to_peak'
    y_axis = 'fr'
    size = ''
    _min_marker_size = 8.0
    _n_dashes = 40  # per boundary line

    # CellExplorer's boundaries, as in phy/apps/cell_type.py.
    trough_to_peak_boundary = 0.425
    acg_tau_rise_boundary = 6.0

    default_snippets = {
        'set_x_axis': 'ctx',
        'set_y_axis': 'cty',
        'set_size': 'cts',
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.boundary_visual = LineVisual()
        self.canvas.add_visual(self.boundary_visual)

        self.select_visual = ScatterVisual(marker='ring')
        self.canvas.add_visual(self.select_visual)

        self.legend_visual = TextVisual()
        self.canvas.add_visual(self.legend_visual, exclude_origins=(self.canvas.panzoom,))

    # Data
    # -------------------------------------------------------------------------

    def get_cluster_data(self, cluster_id):
        """The bound dimensions of a cluster, and its cell type."""
        data = self.cluster_info(cluster_id)
        out = {k: data.get(v, 0.0) for k, v in self.bindings.items()}
        out['cell_type'] = data.get('cell_type', '')
        return out

    def _boundary_x(self):
        return self.x_axis == 'trough_to_peak' and not self.x_axis_log_scale

    def _boundary_y(self):
        return self._boundary_x() and self.y_axis == 'acg_tau_rise' and not self.y_axis_log_scale

    def prepare_position(self):
        """Marker positions, with margins and the boundaries in the data bounds."""
        super().prepare_position()
        x0, y0, x1, y1 = self.data_bounds
        if self._boundary_x():
            b = self.trough_to_peak_boundary
            x0, x1 = min(x0, b), max(x1, b)
        if self._boundary_y():
            tau = self.acg_tau_rise_boundary
            y0, y1 = min(y0, tau), max(y1, tau)
        dx = 0.05 * (x1 - x0) or 1.0
        dy = 0.05 * (y1 - y0) or 1.0
        self.data_bounds = (x0 - dx, y0 - dy, x1 + dx, y1 + dy)

    @property
    def cell_type_counts(self):
        """Number of plotted clusters of each cell type."""
        types = [self.cluster_data[c]['cell_type'] for c in self.all_cluster_ids]
        return {name: types.count(name) for name, _ in LEGEND}

    # Plotting
    # -------------------------------------------------------------------------

    def _update_labels(self):
        self.label_visual.set_data(
            pos=[[-1, -1], [1, 1]],
            text=[
                _AXIS_LABELS.get(self.x_axis, self.x_axis),
                _AXIS_LABELS.get(self.y_axis, self.y_axis),
            ],
            anchor=[[1.25, 3], [-1.05, -1.25]],
        )

    def _plot_boundaries(self):
        """Dashed lines, so that they do not look like the axes' grid."""
        x0, y0, x1, y1 = self.data_bounds
        b, tau = self.trough_to_peak_boundary, self.acg_tau_rise_boundary
        lines = []
        if self._boundary_x():
            lines.append([b, y0, b, y1])
        if self._boundary_y():
            lines.append([b, tau, x1, tau])
        if not lines:
            self.boundary_visual.hide()
            return
        dashes = []
        for xa, ya, xb, yb in lines:
            s = np.linspace(0, 1, 2 * self._n_dashes + 1)
            xs, ys = xa + s * (xb - xa), ya + s * (yb - ya)
            dashes.extend(np.c_[xs[:-1:2], ys[:-1:2], xs[1::2], ys[1::2]])
        self.boundary_visual.set_data(
            pos=np.array(dashes, dtype=np.float64),
            color=(0.95, 0.8, 0.3, 1.0),
            data_bounds=self.data_bounds,
        )
        self.boundary_visual.show()

    def _plot_legend(self):
        """Cell type counts, in the colors of the cell_type color scheme."""
        if self.marker_positions is None or self.color_scheme != 'cell_type':
            self.legend_visual.hide()
            return
        counts = self.cell_type_counts
        self.legend_visual.set_data(
            pos=[[-1, 1]] * len(LEGEND),
            text=[f'{name}: {counts[name]}' for name, _ in LEGEND],
            color=[color for _, color in LEGEND],
            anchor=[[1.05, -1.5 - 2.5 * i] for i in range(len(LEGEND))],
        )
        self.legend_visual.show()

    def plot(self, **kwargs):
        """Make the scatter plot, the boundaries, the legend and the selection."""
        super().plot(**kwargs)
        self._plot_boundaries()
        self._plot_legend()
        self.update_select_color()
        self.update_status()

    def update_color(self):
        super().update_color()
        self._plot_legend()

    def update_select_color(self):
        """Ring the selected clusters in their selection color. The markers
        keep their cell type color."""
        if self.marker_positions is None:
            return
        shown = {cluster_id: i for i, cluster_id in enumerate(self.all_cluster_ids)}
        selected = [
            (i, shown[cluster_id])
            for i, cluster_id in enumerate(
                self.cluster_ids if self.cluster_ids is not None else ()
            )
            if cluster_id in shown
        ]
        if not selected:
            self.select_visual.hide()
            self.canvas.update()
            return
        order, idx = (list(_) for _ in zip(*selected))
        self.select_visual.set_data(
            pos=self.marker_positions[idx],
            color=np.array([selected_cluster_color(i) for i in order]),
            size=2.0 * self.marker_sizes[idx] * self._marker_size + 4.0,
            data_bounds=self.data_bounds,
        )
        self.select_visual.show()
        self.canvas.update()

    def _set_marker_size(self):
        super()._set_marker_size()
        self.update_select_color()

    @property
    def status(self):
        counts = self.cell_type_counts if self.marker_positions is not None else {}
        types = ', '.join(f'{counts.get(name, 0)} {name.lower()}' for name, _ in LEGEND)
        return f'{types}. Color scheme: {self.color_scheme}.'
