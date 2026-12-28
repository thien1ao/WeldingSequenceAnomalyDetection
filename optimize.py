import argparse
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from omegaconf import OmegaConf

from src.data.augment import augment
from src.data.build_dataset import build_dataset
from src.data.prepare import drop_features, load_normalized
from src.helpers import cluster_and_relable_by_size
from src.metrics import aggregate_err, detection_metrics
from src.model_wrapper import MODELS

SELECTION_SEEDS = [0, 1, 2, 3, 4]
TEST_SEEDS = [5, 6, 7, 8, 9]
AGGREGATION = {"ConvAE": ("mean", "topk_mean"), "LSTMAE": ("mean", "topk_mean")}
OUT_DIR = Path("outputs/optuna")


def suggest_params(trial, model):
    params = {
        "lr": trial.suggest_float("lr", 3e-4, 1e-2, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [16, 32, 64]),
    }

    if model == "ConvAE":
        params["hidden_channels"] = trial.suggest_categorical("hidden_channels", [16, 32, 64])
        params["latent_channels"] = trial.suggest_categorical("latent_channels", [2, 4, 8, 16])
        params["kernel_size"] = trial.suggest_categorical("kernel_size", [3, 5, 7, 9])  # odd only
    else:
        params["hidden_size"] = trial.suggest_categorical("hidden_size", [32, 64, 128])
        params["latent"] = trial.suggest_categorical("latent", [4, 8, 16, 32])

    return params


def load_data(cfg, seeds):
    """ {seed: (X with synthetic anomalies, y_true)}, groups """
    pp = cfg["preprocessing"]
    df, features = build_dataset(cfg["data"], pp)
    df, features = drop_features(df, features, cfg["data"]["exclude"])
    X = df.to_numpy()

    g = cfg["experiment"]["grouping"]
    groups = cluster_and_relable_by_size(X, g["n_clusters"], g["random_state"])
    lf = load_normalized(cfg["data"])

    data = {}
    for seed in seeds:
        X_aug, labels = augment(X.copy(), df.index, features, lf, pp["resampler"], pp["n_samples"],
                                {**cfg["augment"], "random_state": seed})
        data[seed] = X_aug, df.index.isin(labels.index)
    return data, groups


def evaluate(model, model_cfg, X, y_true, groups):
    clf = MODELS[model](model_cfg).fit(X)
    x, x_hat = clf.reconstruct(X)
    scores = aggregate_err((x - x_hat) ** 2, *AGGREGATION[model])
    ranks = pd.Series(scores).groupby(groups).rank(pct=True)
    return detection_metrics(y_true, ranks)["pr_auc"]


def optimize(model, cfg, n_trials, seeds=SELECTION_SEEDS):
    data, groups = load_data(cfg, seeds)
    base = cfg["detectors"][model]

    def objective(trial):
        model_cfg = {**base, **suggest_params(trial, model)}
        values = []
        for step, seed in enumerate(seeds):
            values.append(evaluate(model, model_cfg, *data[seed], groups))
            trial.report(float(np.mean(values)), step)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(values))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(
        study_name=model,
        storage=f"sqlite:///{OUT_DIR / 'study.db'}",
        load_if_exists=True,   # continue an interrupted study
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=1),
    )

    if not study.trials:       # trial 0 = current config
        names = suggest_params(optuna.trial.FixedTrial(base), model)
        study.enqueue_trial({name: base[name] for name in names})

    study.optimize(objective, n_trials=n_trials)
    return study


def compare_on_test(model, cfg, best_params, seeds=TEST_SEEDS):
    """ PR-AUC of the current and the tuned config on unseen seeds """
    data, groups = load_data(cfg, seeds)
    base = cfg["detectors"][model]
    configs = {"default": base, "tuned": {**base, **best_params}}

    return pd.DataFrame({name: {seed: evaluate(model, c, *data[seed], groups) for seed in seeds}
                         for name, c in configs.items()}).rename_axis("seed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(AGGREGATION), default="ConvAE")
    parser.add_argument("--trials", type=int, default=40)
    args = parser.parse_args()

    cfg = OmegaConf.to_container(OmegaConf.load("config/config.yaml"), resolve=True)
    study = optimize(args.model, cfg, args.trials)

    print(f"best PR-AUC (selection seeds): {study.best_value:.3f}")
    print(study.best_params)

    test = compare_on_test(args.model, cfg, study.best_params)
    test.to_csv(OUT_DIR / f"test_{args.model}.csv")
    print(test.agg(["mean", "std"]).round(3))


# python optimize.py --model ConvAE --trials 40

