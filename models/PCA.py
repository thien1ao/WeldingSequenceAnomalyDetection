import numpy as np
from sklearn.decomposition import PCA as SklearnPCA
from sklearn.preprocessing import StandardScaler


class PCA():
    def __init__(self, cfg):
        self.n_components = cfg["n_components"]
        self.standardize = cfg["standardize"]
        self.random_state = cfg["random_state"]
        self.seq_len = cfg["seq_len"]
        self.model_name = 'PCA'

    def _transform(self, x):
        x = np.asarray(x, dtype=float).reshape(len(x), -1)
        return self.scaler_.transform(x) if self.standardize else x

    def fit(self, x, y=None):
        x = np.asarray(x, dtype=float).reshape(len(x), -1)
        self.scaler_ = StandardScaler().fit(x) if self.standardize else None
        x = self._transform(x)

        self.pca_ = SklearnPCA(n_components=self.n_components, random_state=self.random_state).fit(x)
        self.decision_scores_ = self._score(x)
        return self

    def _score(self, x):
        recon = self.pca_.inverse_transform(self.pca_.transform(x))
        return ((x - recon) ** 2).sum(axis=1)

    def decision_function(self, x):
        return self._score(self._transform(x))

    def reconstruct(self, x):
        x = self._transform(x)
        x_hat = self.pca_.inverse_transform(self.pca_.transform(x))
        shape = (len(x), -1, self.seq_len)
        return x.reshape(shape), x_hat.reshape(shape)
