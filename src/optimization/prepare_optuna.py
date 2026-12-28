import pandas as pd

from src.data.augment import augment
from src.data.build_dataset import build_dataset
from src.data.prepare import drop_features, load_normalized
from src.helpers import cluster_and_relable_by_size
from src.metrics import aggregate_err, detection_metrics
from src.model_wrapper import MODELS


def optimizable_models(cfg):
    search_space = cfg["optimization"]["search_space"]
    return [model for model in search_space if model != "common"]


def suggest_params(trial, model, search_space):
    space = {**search_space["common"], **search_space[model]}
    params = {}

    for name, p in space.items():
        if p["type"] == "float":
            params[name] = trial.suggest_float(name, p["low"], p["high"], log=p["log"])
        elif p["type"] == "categorical":
            params[name] = trial.suggest_categorical(name, p["choices"])

    return params


def load_data(cfg, seeds):
    pp = cfg["preprocessing"]
    df, features = build_dataset(cfg["data"], pp)
    df, features = drop_features(df, features, cfg["data"]["exclude"])
    X = df.to_numpy()

    g = cfg["experiment"]["grouping"]
    groups = cluster_and_relable_by_size(X, g["n_clusters"], g["random_state"])
    lf = load_normalized(cfg["data"])

    data = {}

    for seed in seeds:
        aug_cfg = {**cfg["augment"], "random_state": seed}
        X_aug, labels = augment(X.copy(), df.index, features, lf, pp["resampler"], pp["n_samples"], aug_cfg)
        data[seed] = X_aug, df.index.isin(labels.index)
    return data, groups


def evaluate_optuna(model, model_cfg, X, y_true, groups):
    clf = MODELS[model](model_cfg).fit(X)
    x, x_hat = clf.reconstruct(X)

    err = (x - x_hat)**2
    scores = aggregate_err(err, model_cfg["time_aggregation"], model_cfg["feature_aggregation"])
    
    ranks = pd.Series(scores).groupby(groups).rank(pct=True)
    return detection_metrics(y_true, rank)["pr_auc"]