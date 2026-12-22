import numpy as np
from sklearn.ensemble import IsolationForest as SklearnIsolationForest


class IsolationForest():
    def __init__(self, cfg):
        self.n_estimators = cfg["n_estimators"]
        self.max_samples = cfg["max_samples"]
        self.max_features = cfg["max_features"]
        self.random_state = cfg["random_state"]
        self.n_jobs = cfg["n_jobs"]
        self.model_name = 'IsolationForest'

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float).reshape(len(X), -1)
        self.forest_ = SklearnIsolationForest(n_estimators=self.n_estimators, max_samples=self.max_samples,
                                              max_features=self.max_features, random_state=self.random_state,
                                              n_jobs=self.n_jobs).fit(X)

        self.decision_scores_ = self.decision_function(X)
        return self

    def decision_function(self, X):
        X = np.asarray(X, dtype=float).reshape(len(X), -1)
        return -self.forest_.score_samples(X)
