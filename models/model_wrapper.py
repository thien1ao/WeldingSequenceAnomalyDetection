from models.IsolationForest import IsolationForest
from models.PCA import PCA
from models.LOF import LOF
from models.KNN import KNN
from models.LSTMAE import LSTMAE
from models.ConvAE import ConvAE
from models.USAD import USAD


Pool = ['PCA', 'IsolationForest', 'KNN', 'LOF', 'LSTMAE', 'ConvAE', 'USAD']


def run(model_name, data, cfg):
    if model_name not in Pool:
        raise ValueError(f"Unknown model '{model_name}', available: {Pool}")
    fn_to_call = globals()[f'run_{model_name}']
    return fn_to_call(data, cfg)


def run_PCA(data, cfg):
    clf = PCA(cfg)
    clf.fit(data)
    return clf.decision_scores_.ravel()


def run_IsolationForest(data, cfg):
    clf = IsolationForest(cfg)
    clf.fit(data)
    return clf.decision_scores_.ravel()


def run_LOF(data, cfg):
    clf = LOF(cfg)
    clf.fit(data)
    return clf.decision_scores_.ravel()


def run_KNN(data, cfg):
    clf = KNN(cfg)
    clf.fit(data)
    return clf.decision_scores_.ravel()


def run_LSTMAE(data, cfg):
    clf = LSTMAE(cfg)
    clf.fit(data)
    return clf.decision_scores_.ravel()


def run_ConvAE(data, cfg):
    clf = ConvAE(cfg)
    clf.fit(data)
    return clf.decision_scores_.ravel()


def run_USAD(data, cfg):
    clf = USAD(cfg)
    clf.fit(data)
    return clf.decision_scores_.ravel()