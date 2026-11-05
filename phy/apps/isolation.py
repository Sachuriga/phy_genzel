"""Isolation distance and L-ratio of a cluster in PC feature space, as
SpikeInterface's 'mahalanobis' quality metric, which HM_Tracker step r writes to
cluster_isolation_distance.tsv and cluster_l_ratio.tsv.

SpikeInterface (spikeinterface.metrics.quality, 0.104) computes them on up to
500 random spikes of each unit (its random_spikes extension), with the PC
projections of every spike on the unit's sparsity channels (zero on the
channels outside the spike's own unit). The other spikes are those of the
units whose extremum channel is on the unit's channels.

"""

# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------

import numpy as np
from scipy.stats import chi2

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

# SpikeInterface's random_spikes default (max_spikes_per_unit).
MAX_SPIKES_PER_CLUSTER = 500


# -----------------------------------------------------------------------------
# Functions
# -----------------------------------------------------------------------------


def sample_spikes(spike_ids, max_spikes=MAX_SPIKES_PER_CLUSTER, seed=0):
    """Up to `max_spikes` of `spike_ids`, drawn uniformly without replacement
    and sorted, as SpikeInterface's random_spikes (method 'uniform'). The same
    seed gives the same spikes."""
    spike_ids = np.asarray(spike_ids)
    if len(spike_ids) <= max_spikes:
        return spike_ids
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(spike_ids, size=max_spikes, replace=False))


def mahalanobis_metrics(features_self, features_other):
    """(isolation distance, L-ratio) of a cluster, as SpikeInterface's
    mahalanobis_metrics().

    Parameters
    ----------
    features_self : array-like
        The features of the cluster's spikes, `(n_self, n_features)`.
    features_other : array-like
        The features of the other spikes, `(n_other, n_features)`.

    The Mahalanobis distances are taken from the cluster's mean, with the
    cluster's covariance. The isolation distance (Harris et al., 2001) is the
    squared distance of the n-th closest other spike, with
    n = min(n_self, n_other). The L-ratio (Schmitzer-Torbert et al., 2005) sums
    the chi-squared survival function (n_features degrees of freedom) of the
    other spikes' squared distances, divided by n_self.

    Both are NaN when n < 2 or when the cluster's covariance is singular, as
    it is when the cluster has no more spikes than features (SpikeInterface
    then returns rounding noise, like 1e16, unless the inversion fails).

    """
    x = np.asarray(features_self, dtype=np.float64)
    y = np.asarray(features_other, dtype=np.float64)
    if min(len(x), len(y)) < 2:
        return np.nan, np.nan
    x, y = x.reshape(len(x), -1), y.reshape(len(y), -1)
    if len(x) <= x.shape[1]:
        return np.nan, np.nan
    try:
        vi = np.linalg.inv(np.atleast_2d(np.cov(x, rowvar=False)))
    except np.linalg.LinAlgError:
        return np.nan, np.nan
    # The squared distances of scipy's cdist(..., 'mahalanobis'), much faster.
    # A negative one (an ill-conditioned covariance) is NaN, as cdist's sqrt.
    z = y - x.mean(axis=0)
    d2 = np.einsum('ij,ij->i', z @ vi, z)
    d2[d2 < 0] = np.nan
    d2 = np.sort(d2)
    n = min(len(x), len(y))
    l_ratio = np.sum(chi2.sf(d2, x.shape[1])) / len(x)
    return float(d2[n - 1]), float(l_ratio)
