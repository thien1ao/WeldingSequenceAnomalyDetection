import numpy as np
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler


class LOF():
    def __init__(self, cfg):
        self.n_neighbors = cfg["n_neighbors"]
        self.metric = cfg["metric"]
        self.standardize = cfg["standardize"]
        self.n_jobs = cfg["n_jobs"]
        self.model_name = 'LOF'

    def _transform(self, X):
        X = np.asarray(X, dtype=float).reshape(len(X), -1)
        return self.scaler_.transform(X) if self.standardize else X

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float).reshape(len(X), -1)
        self.scaler_ = StandardScaler().fit(X) if self.standardize else None
        X = self._transform(X)

        self.lof_ = LocalOutlierFactor(n_neighbors=self.n_neighbors, metric=self.metric,
                                       novelty=True, n_jobs=self.n_jobs).fit(X)

        self.decision_scores_ = -self.lof_.negative_outlier_factor_
        return self

    def decision_function(self, X):
        return -self.lof_.score_samples(self._transform(X))
