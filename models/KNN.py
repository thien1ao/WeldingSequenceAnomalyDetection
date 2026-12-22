import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


class KNN():
    def __init__(self, cfg):
        if cfg["method"] not in ('largest', 'mean', 'median'):
            raise ValueError(f"unknown method {cfg['method']}")

        self.n_neighbors = cfg["n_neighbors"]
        self.method = cfg["method"]
        self.metric = cfg["metric"]
        self.standardize = cfg["standardize"]
        self.n_jobs = cfg["n_jobs"]
        self.model_name = 'KNN'

    def _transform(self, X):
        X = np.asarray(X, dtype=float).reshape(len(X), -1)
        return self.scaler_.transform(X) if self.standardize else X

    def _aggregate(self, dist):
        if self.method == 'largest':
            return dist[:, -1]
        if self.method == 'mean':
            return dist.mean(axis=1)
        return np.median(dist, axis=1)

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float).reshape(len(X), -1)
        self.scaler_ = StandardScaler().fit(X) if self.standardize else None
        X = self._transform(X)

        self.nn_ = NearestNeighbors(n_neighbors=self.n_neighbors, metric=self.metric, n_jobs=self.n_jobs).fit(X)
        dist, _ = self.nn_.kneighbors(X, n_neighbors=self.n_neighbors + 1)
        self.decision_scores_ = self._aggregate(dist[:, 1:])
        return self

    def decision_function(self, X):
        dist, _ = self.nn_.kneighbors(self._transform(X))
        return self._aggregate(dist)
