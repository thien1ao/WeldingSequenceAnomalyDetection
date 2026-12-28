import argparse
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from hydra import compose, initialize
from omegaconf import OmegaConf

from optimization.prepare_optimisation import load_data, suggest_params, evaluate, optimizable_models


def load_config():
    with initialize(config_path="../config", version_base="1.3"):
        return OmegaConf.to_container(compose(config_name="config"), resolve=True)


def optimize(model, cfg, n_trials):
    opt = cfg["optimization"]
    out_dir = Path(opt["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    seeds = opt["selection_seeds"]
    data, groups = load_data(cfg, seeds)
    base = cfg["detectors"][model]

    def objective(trial):
        model_cfg = {**base, **suggest_params(trial, model, opt["search_space"])}
        values = []

        for step, seed in enumerate(seeds):
            values.append(evaluate(model, model_cfg, *data[seed], groups))
            trial.report(float(np.mean(values)), step)
            
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(values))

    study = optuna.create_study(study_name=model, storage=f"sqlite:///{out_dir / 'study.db'}", load_if_exists=True,
                                direction="maximize", sampler=optuna.samplers.TPESampler(seed=opt["sampler_seed"]),
                                pruner=optuna.pruners.MedianPruner(**opt["pruner"]))

    if not study.trials:
        names = suggest_params(optuna.trial.FixedTrial(base), model, opt["search_space"])
        study.enqueue_trial({name: base[name] for name in names})

    study.optimize(objective, n_trials=n_trials)
    return study


def compare_current_and_tuned(model, cfg, best_params):
    seeds = cfg["optimization"]["test_seeds"]
    data, groups = load_data(cfg, seeds)
    base = cfg["detectors"][model]

    configs = {"default": base, "tuned": {**base, **best_params}}

    return pd.DataFrame({
        name: {seed: evaluate(model, c, *data[seed], groups) for seed in seeds}
        for name, c in configs.items()
    }).rename_axis("seed")


def main():
    cfg = load_config()
    opt = cfg["optimization"]

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=optimizable_models(cfg), default=optimizable_models(cfg)[0])
    parser.add_argument("--trials", type=int, default=opt["n_trials"])
    args = parser.parse_args()

    study = optimize(args.model, cfg, args.trials)
    print(f"best PR-AUC (selection seeds): {study.best_value:.3f}")
    print(study.best_params)

    test = compare_on_test(args.model, cfg, study.best_params)
    test.to_csv(Path(opt["output_dir"]) / f"test_{args.model}.csv")
    print(test.agg(["mean", "std"]).round(3))


if __name__ == "__main__":
    main()