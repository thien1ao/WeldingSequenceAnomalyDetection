from models.IsolationForest import IsolationForest
from models.PCA import PCA
from models.LOF import LOF
from models.KNN import KNN
from models.LSTMAE import LSTMAE
from models.ConvAE import ConvAE

from src.metrics import aggregate_err


MODELS = {
    "PCA": PCA, 
    "IsolationForest": IsolationForest, 
    "KNN": KNN, 
    "LOF": LOF,
    "LSTMAE": LSTMAE,
    "ConvAE": ConvAE
}


def run(model_name, data, cfg):
    clf = MODELS[model_name](cfg)
    clf.fit(data)

    aggegation_method = cfg["aggegation_method"]
    if aggegation_method == "mean":
         return np.asarray(clf.decision_scores_).ravel()

    x, x_hat = clf.reconstruct(data)
    errs = (x - x_hat) ** 2
    return aggregate_err(errs, cfg.get("time_aggregation", "mean"), cfg.get("feature_aggregation", "topk_mean"))