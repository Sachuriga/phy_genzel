"""Live isolation distance and L-ratio (isolation.py, IsolationMixin): step r's
SpikeInterface 'mahalanobis' metric, computed from the current clusters."""

import numpy as np
import scipy.spatial.distance
import scipy.stats

from ..base import IsolationMixin
from ..isolation import MAX_SPIKES_PER_CLUSTER, mahalanobis_metrics, sample_spikes
from .test_base import MyController, MyModel

# Metric
# -----------------------------------------------------------------------------


def _spikeinterface_mahalanobis(x, y):
    """SpikeInterface's mahalanobis_metrics() (0.104), for one unit."""
    mean_value = np.mean(x, 0, keepdims=True)
    VI = np.linalg.inv(np.cov(x.T))
    d = np.sort(scipy.spatial.distance.cdist(mean_value, y, 'mahalanobis', VI=VI)[0])
    n = min(len(x), len(y))
    l_ratio = np.sum(1 - scipy.stats.chi2.cdf(d**2, x.shape[1])) / len(x)
    return d[n - 1] ** 2, l_ratio


def test_mahalanobis_metrics_hand_values():
    # Mean 0, covariance 2/3 * identity: the squared distance of a point at
    # radius r is 1.5 * r**2.
    own = [[1, 0], [-1, 0], [0, 1], [0, -1]]
    other = [[r, 0] for r in (1, 2, 3, 4, 5)]
    d2 = 1.5 * np.arange(1, 6) ** 2
    isolation_distance, l_ratio = mahalanobis_metrics(own, other)
    # The 4th closest of the other spikes (n = min(4, 5)).
    assert np.isclose(isolation_distance, 24.0)
    # With 2 degrees of freedom, the chi-squared survival function is exp(-x / 2).
    assert np.isclose(l_ratio, np.exp(-d2 / 2).sum() / 4)
    # One feature: mean 1, variance 2.
    assert np.isclose(mahalanobis_metrics([[0], [2]], [[1], [3], [5]])[0], 2.0)


def test_mahalanobis_metrics_nan():
    own = [[1, 0], [-1, 0], [0, 1], [0, -1]]
    # Fewer than 2 spikes on either side.
    assert np.isnan(mahalanobis_metrics(own, [[1, 1]])).all()
    assert np.isnan(mahalanobis_metrics([[1, 1]], own)).all()
    assert np.isnan(mahalanobis_metrics(own, np.zeros((0, 2)))).all()
    # Singular covariance.
    assert np.isnan(mahalanobis_metrics([[0, 0], [1, 1], [2, 2]], own)).all()
    # As many spikes as features: singular too, whatever the rounding.
    rng = np.random.default_rng(0)
    assert np.isnan(
        mahalanobis_metrics(rng.normal(size=(12, 12)), rng.normal(size=(30, 12)))
    ).all()
    assert np.isfinite(
        mahalanobis_metrics(rng.normal(size=(13, 12)), rng.normal(size=(9, 12)))
    ).all()


def test_mahalanobis_metrics_spikeinterface():
    rng = np.random.default_rng(0)
    for n_own, n_other in ((500, 3000), (500, 200), (40, 40)):
        x = rng.normal(size=(n_own, 12))
        y = rng.normal(loc=0.5, scale=2.0, size=(n_other, 12))
        assert np.allclose(mahalanobis_metrics(x, y), _spikeinterface_mahalanobis(x, y))


def test_sample_spikes():
    spike_ids = np.arange(100, 1300)
    assert np.array_equal(sample_spikes(spike_ids[:400]), spike_ids[:400])
    s = sample_spikes(spike_ids, seed=3)
    assert len(s) == MAX_SPIKES_PER_CLUSTER == 500
    assert np.all(np.diff(s) > 0)
    assert np.isin(s, spike_ids).all()
    assert np.array_equal(s, sample_spikes(spike_ids, seed=3))
    assert not np.array_equal(s, sample_spikes(spike_ids, seed=4))


# Controller
# -----------------------------------------------------------------------------


class IsolationController(IsolationMixin, MyController):
    """The peak channel of cluster c is c % 8, its channels c % 8 ... (c + 4) % 8
    (MyController's best channels)."""


class _Model(MyModel):
    def __init__(self):
        super().__init__()
        # Own copy of the clusters 0-31: a merge edits spike_clusters in place,
        # and MyModel's arrays are shared by every test (spike_templates is
        # never edited).
        self.spike_clusters = self.spike_templates.copy()
        self.features = np.random.default_rng(0).normal(size=(self.n_spikes, self.n_channels, 3))

    def get_features(self, spike_ids, channel_ids):
        return self.features[spike_ids][:, channel_ids]


class _Table:
    """Records the rows changed in a cluster view."""

    def __init__(self):
        self.rows = {}

    def change(self, rows):
        self.rows.update({row['id']: row for row in rows})


def _controller(tempdir, model):
    return IsolationController(
        dir_path=tempdir,
        config_dir=tempdir / 'config',
        model=model,
        clear_cache=True,
        enable_threading=False,
    )


def _expected(controller, cluster_id):
    """The metrics of a cluster against the other clusters whose peak channel
    is on its channels."""
    clustering = controller.supervisor.clustering
    channels = controller.get_best_channels(cluster_id)
    neighbors = [
        c
        for c in clustering.cluster_ids
        if c != cluster_id and controller.get_best_channel(c) in channels
    ]
    features = controller.model.features

    def _f(c):
        spike_ids = sample_spikes(clustering.spikes_per_cluster[c], seed=int(c))
        return features[spike_ids][:, channels].reshape(len(spike_ids), -1)

    return mahalanobis_metrics(_f(cluster_id), np.concatenate([_f(c) for c in neighbors]))


def _same(a, b):
    return np.allclose(a, b, equal_nan=True)


def test_isolation_columns(tempdir):
    model = _Model()
    cluster_ids = np.unique(model.spike_clusters)
    # What step r's .tsv files would hold: replaced by the live values.
    model.metadata = {
        'group': {},
        'isolation_distance': {int(c): 99.0 for c in cluster_ids},
        'l_ratio': {int(c): 99.0 for c in cluster_ids},
    }
    controller = _controller(tempdir, model)
    supervisor = controller.supervisor
    assert supervisor.columns[:4] == [
        'id',
        'isi_violations_ratio',
        'isi_violations_fraction',
        'isolation_distance',
    ]
    assert 'l_ratio' in supervisor.columns
    assert 'isolation_distance' not in supervisor.cluster_meta.fields

    c = int(cluster_ids[0])
    info = supervisor.get_cluster_info(c)
    assert _same((info['isolation_distance'], info['l_ratio']), _expected(controller, c))
    assert np.isfinite(info['isolation_distance']) and info['isolation_distance'] != 99.0
    # At most n_spikes_isolation spikes of each cluster.
    assert (
        len(controller._get_isolation_spike_ids(c))
        == 500
        < len(supervisor.clustering.spikes_per_cluster[c])
    )
    controller.close()


def test_isolation_merge_updates_neighbors(tempdir):
    controller = _controller(tempdir, _Model())
    supervisor = controller.supervisor
    table = supervisor.cluster_view = _Table()
    cluster_ids = [int(c) for c in supervisor.clustering.cluster_ids]
    before = {c: supervisor.get_cluster_info(c)['isolation_distance'] for c in cluster_ids}
    neighbors = {c: controller._get_isolation_neighbors(c) for c in cluster_ids}

    # Clusters 1 and 2 (peak channels 1 and 2) are merged.
    up = supervisor.merge([1, 2])
    merged = up.added[0]
    info = supervisor.get_cluster_info(merged)
    assert _same((info['isolation_distance'], info['l_ratio']), _expected(controller, merged))

    # The rows of the clusters whose neighbors changed are updated, with
    # their new values; the others are not.
    changed = {
        c
        for c in cluster_ids
        if c not in (1, 2) and neighbors[c] != controller._get_isolation_neighbors(c)
    }
    assert changed and set(table.rows) == changed
    for c in changed:
        row = table.rows[c]
        assert _same((row['isolation_distance'], row['l_ratio']), _expected(controller, c))
    # The n-th closest other spike can stay the same one, but not for all.
    assert any(table.rows[c]['isolation_distance'] != before[c] for c in changed)

    # Undo: back to the first values.
    table.rows.clear()
    supervisor.undo()
    assert set(table.rows) == changed
    for c in changed:
        assert _same(table.rows[c]['isolation_distance'], before[c])

    # A label change does not recompute anything.
    table.rows.clear()
    supervisor.label('group', 'good', cluster_ids=[cluster_ids[0]])
    assert not table.rows
    controller.close()


def test_isolation_missing_features(tempdir):
    model = _Model()
    # Spikes without features (pc_feature_spike_ids.npy) are left out.
    model.features[::7] = np.nan
    controller = _controller(tempdir, model)
    assert np.isfinite(controller.get_isolation_distance(0))
    controller.close()


def test_isolation_without_features(tempdir):
    model = _Model()
    model.features = None
    model.metadata = {'group': {}, 'isolation_distance': {0: 20.0}}
    controller = _controller(tempdir, model)
    columns = controller.supervisor.columns
    # The .tsv column is shown as before.
    assert columns[3] == 'isolation_distance'
    assert 'l_ratio' not in columns
    assert controller.supervisor.get_cluster_info(0)['isolation_distance'] == 20.0
    controller.close()
