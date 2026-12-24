from models.IsolationForest import IsolationForest
from models.PCA import PCA
from models.LOF import LOF
from models.KNN import KNN
from models.LSTMAE import LSTMAE
from models.ConvAE import ConvAE


MODELS = {
    "PCA": PCA,
    "IsolationForest": IsolationForest,
    "KNN": KNN,
    "LOF": LOF,
    "LSTMAE": LSTMAE,
    "ConvAE": ConvAE,
}


def run(model_name, data, cfg):
    if model_name not in MODELS:
        raise ValueError(f"Unknown model '{model_name}', available: {list(MODELS)}")

    clf = MODELS[model_name](cfg)
    clf.fit(data)
    return clf.decision_scores_.ravel()