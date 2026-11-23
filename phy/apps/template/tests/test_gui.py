"""Testing the Template GUI."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import logging
import re
import unittest
from pathlib import Path

import numpy as np
from phylib.io.model import get_template_params, load_model
from phylib.io.tests.conftest import _make_dataset
from phylib.utils.testing import captured_output

from phy.apps.tests.test_base import BaseControllerTests, GlobalViewsTests, MinimalControllerTests
from phy.cluster.views import CellTypeView

from ..gui import TemplateController, TemplateFeatureView, template_describe

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def _template_controller(tempdir, dir_path, **kwargs):
    kwargs.update(get_template_params(dir_path / 'params.py'))
    return TemplateController(
        config_dir=tempdir / 'config',
        plugin_dirs=[plugins_dir()],
        clear_cache=kwargs.pop('clear_cache', True),
        clear_state=True,
        enable_threading=False,
        **kwargs,
    )


def test_template_describe(qtbot, tempdir):
    model = load_model(_make_dataset(tempdir, param='dense', has_spike_attributes=False))
    try:
        with captured_output() as (stdout, stderr):
            template_describe(model.dir_path / 'params.py')
    finally:
        model.close()
    assert '314' in stdout.getvalue()


def test_template_controller_close(tempdir):
    dataset = _make_dataset(tempdir, param='dense', has_spike_attributes=False)
    controller = _template_controller(tempdir, dataset.parent)
    mmaps = list(controller.model.traces._mmaps)

    controller.close()

    assert all(arr._mmap.closed for arr in mmaps)


class TemplateControllerTests(GlobalViewsTests, BaseControllerTests):
    """Base template controller tests."""

    @classmethod
    def _create_dataset(cls, tempdir):  # pragma: no cover
        """To be overridden in child classes."""
        raise NotImplementedError()

    @classmethod
    def get_controller(cls, tempdir):
        cls._dataset = cls._create_dataset(tempdir)
        return _template_controller(tempdir, cls._dataset.parent)

    @property
    def template_feature_view(self):
        return self.gui.list_views(TemplateFeatureView)[0]

    def test_template_feature_view_split(self):
        self.next()
        self.next()
        self.assertEqual(len(self.selected), 2)
        # Need 2 selected clusters to split in the template feature view.

        n = max(self.cluster_ids)
        self.lasso(self.template_feature_view)
        self.split()

        # Split one cluster => Two new clusters should be selected after the split.
        self.assertTrue((n + 1) in self.selected)

    def test_template_split_init(self):
        self.supervisor.actions.split_init()

    def test_cell_type_view(self):
        """The cell type columns are in the cluster view, and the cell type view opens
        with the cell_type color scheme."""
        for name in ('trough_to_peak', 'acg_tau_rise', 'cell_type'):
            assert name in self.supervisor.columns
        info = self.supervisor.get_cluster_info(int(self.cluster_ids[0]))
        assert np.isfinite(info['trough_to_peak'])
        self.gui.create_and_add_view('CellTypeView')
        self.qtbot.wait(250)
        view = self.gui.list_views(CellTypeView)[0]
        assert view.color_scheme == 'cell_type'
        assert len(view.all_cluster_ids)
        self.next()
        assert not view.select_visual._hidden

    def test_y0_isolation_distance_live(self):
        """After a merge (and its undo), the cluster view rows of the clusters whose
        neighbors changed get their new isolation distance and L-ratio. (Named to
        run late: the merge uses up a cluster id, which tests like
        test_template_feature_view_split do not expect.)"""
        if self.model.features is None:  # the misc dataset has no pc_features.npy
            assert 'l_ratio' not in self.supervisor.columns
            return
        assert self.cluster_view.columns[3] == 'isolation_distance'
        controller = self.controller
        # The test clusters have fewer spikes than features, so their values are
        # NaN: show the neighbors they are computed with instead.
        get_metrics = controller._get_isolation_metrics
        controller._get_isolation_metrics = lambda c, neighbors: (
            float(len(neighbors)),
            float(sum(neighbors)),
        )
        try:
            ids = sorted(
                (int(c) for c in self.cluster_ids),
                key=lambda c: -len(self.supervisor.clustering.spikes_per_cluster[c]),
            )
            neighbors = {c: controller._get_isolation_neighbors(c) for c in ids}
            merged = ids[:2]
            self.supervisor.actions.merge(merged)
            self.supervisor.block()
            changed = [
                c
                for c in ids
                if c not in merged and controller._get_isolation_neighbors(c) != neighbors[c]
            ]
            assert changed

            def _check(c, neighbors):
                rows = {row['id']: row for row in self.cluster_view._model._rows}
                assert rows[c]['isolation_distance'] == len(neighbors)
                assert rows[c]['l_ratio'] == sum(neighbors)

            for c in changed:
                _check(c, controller._get_isolation_neighbors(c))
            self.undo()
            for c in changed:
                _check(c, neighbors[c])
        finally:
            controller._get_isolation_metrics = get_metrics

    def test_spike_attribute_views(self):
        """Open all available spike attribute views."""
        view_names = [
            name for name in self.controller.view_creator.keys() if name.startswith('Spike')
        ]
        for name in view_names:
            self.gui.create_and_add_view(name)
            self.qtbot.wait(250)


class TemplateControllerDenseTests(TemplateControllerTests, unittest.TestCase):
    """Template controller with a dense dataset."""

    @classmethod
    def _create_dataset(cls, tempdir):
        return _make_dataset(tempdir, param='dense', has_spike_attributes=False)

    def test_amplitude_view(self):
        """Change the amplitude type in the amplitude view."""
        self.next()
        for _ in range(4):
            self.amplitude_view.next_amplitudes_type()
        self.amplitude_view.previous_amplitudes_type()

    def test_z1_close_reopen(self):
        cluster_ids = self.cluster_ids
        spike_clusters = self.supervisor.clustering.spike_clusters

        # Save.
        self.supervisor.save()

        # Close the GUI.
        self.__class__._close_gui()
        self.__class__._controller.close()

        # Recreate the controller from the saved dataset.
        self.__class__._controller = _template_controller(
            self.__class__._tempdir, self.__class__._dataset.parent, clear_cache=False
        )
        self.__class__._create_gui()

        # Check that the data has been saved.
        self.assertTrue(np.all(self.cluster_ids == cluster_ids))
        self.assertTrue(np.all(self.supervisor.clustering.spike_clusters == spike_clusters))

        # Check the label.
        for cl, val in self.model.metadata[self.__class__._label_name].items():
            self.assertEqual(val, self.__class__._label_value)


class TemplateControllerSparseTests(TemplateControllerTests, unittest.TestCase):
    """Template controller with a sparse dataset."""

    @classmethod
    def _create_dataset(cls, tempdir):
        return _make_dataset(tempdir, param='sparse')


class TemplateControllerMiscTests(TemplateControllerTests, unittest.TestCase):
    """Template controller with a misc model."""

    @classmethod
    def _create_dataset(cls, tempdir):
        return _make_dataset(tempdir, param='misc')

    def test_a1_template_similarity(self):
        self.cluster_view.sort_by('id', 'desc')
        cl = 63
        self.supervisor.select_actions.select(cl)
        self.next()
        self.similarity_view.sort_by('id', 'desc')

        self.assertEqual(self.selected, [cl])

        self.next()
        self.assertEqual(self.selected, [cl, cl - 1])

        self.next()
        self.assertEqual(self.selected, [cl, cl - 2])

        self.merge()

        self.next_best()
        self.next()
        self.assertEqual(self.selected, [cl - 1, cl + 1])

    def test_template_feature_view_split(self):
        # NOTE; the misc dataset has no template_features.
        return


# ------------------------------------------------------------------------------
# Test plugins
# ------------------------------------------------------------------------------


def plugins_dir():
    """Path to the directory with the builtin plugins."""
    return (Path(__file__).parent / '../../../../plugins').resolve()


def plugin_paths():
    """Iterate over the plugin files."""
    assert plugins_dir().exists()
    yield from sorted(plugins_dir().glob('*.py'))


def plugin_names():
    """Iterate over the builtin plugin names."""
    pattern = re.compile(r'class (\w+)\(IPlugin\)\:')
    for plugin_path in plugin_paths():
        yield pattern.search(Path(plugin_path).read_text()).group(1)


def _make_plugin_test_case(plugin_name):
    """Generate a special test class with a plugin attached to the controller."""

    class TemplateControllerPluginTests(MinimalControllerTests, unittest.TestCase):
        @classmethod
        def _create_dataset(cls, tempdir):
            return _make_dataset(tempdir, param='dense', has_spike_attributes=False)

        @classmethod
        def get_controller(cls, tempdir):
            cls._dataset = cls._create_dataset(tempdir)
            return _template_controller(tempdir, cls._dataset.parent, plugins=[plugin_name])

        def test_a1_plugin_attached(self):
            """Check that the plugin has been attached."""
            self.assertTrue(plugin_name in self.controller.attached_plugins)

        def test_a2_minimal(self):
            """Select one cluster."""
            self.supervisor.reset_wizard()
            self.next_best()
            self.next()
            self.assertEqual(len(self.selected), 2)

    return TemplateControllerPluginTests


# Dynamically define test classes for each builtin plugin.
for plugin_name in plugin_names():
    globals()[f'TemplateController{plugin_name}Tests'] = _make_plugin_test_case(plugin_name)


class TemplateControllerReclusterTests(MinimalControllerTests, unittest.TestCase):
    """The bundled recluster plugin, which is not in the plugins directory."""

    @classmethod
    def get_controller(cls, tempdir):
        dataset = _make_dataset(tempdir, param='dense', has_spike_attributes=False)
        return _template_controller(tempdir, dataset.parent, plugins=['ReclusterPlugin'])

    def next_neighbor(self):
        self.supervisor.select_actions.next_reclustered_neighbor()
        self.supervisor.block()

    def test_next_reclustered_neighbor(self):
        if not hasattr(self.supervisor.actions, 'recluster_n'):  # pragma: no cover
            self.skipTest('scikit-learn is not installed.')
        s = self.supervisor

        # Nothing was reclustered yet: the selection is left alone.
        self.next_best()
        (cl,) = self.selected
        self.next_neighbor()
        self.assertEqual(self.selected, [cl])

        # The other clusters, the nearest to the cluster on the probe first.
        def distance(c):
            pos = self.model.channel_positions
            best = self.controller.get_best_channel
            return float(np.linalg.norm(pos[best(c)] - pos[best(cl)]))

        others = [c for c in self.cluster_ids if c != cl]
        # NOTE: the similarity is zero everywhere in the mock dataset.
        self.assertFalse(any(sim for c, sim in s.similarity(cl) if c != cl))

        before = set(self.cluster_ids)
        s.actions.recluster_n(2)
        s.block()
        new = sorted(set(self.cluster_ids) - before)
        self.assertEqual(len(new), 2)
        self.assertEqual(self.selected, new)

        # Each press moves on to the following neighbor, never to the new clusters.
        visited = []
        for _ in range(3):
            self.next_neighbor()
            self.assertEqual(len(self.selected), 1)
            visited.append(self.selected[0])
        self.assertEqual(len(set(visited)), 3)
        self.assertFalse(set(visited) & set(new))
        distances = [distance(c) for c in visited]
        self.assertEqual(distances, sorted(distances))
        self.assertEqual(distances[0], min(distance(c) for c in others))

        # Merging the new clusters back keeps the place in the list of neighbors.
        s.select(new)
        s.block()
        self.merge()
        merged = self.selected
        self.next_neighbor()
        self.assertEqual(len(self.selected), 1)
        self.assertNotIn(self.selected[0], visited + new + merged)
