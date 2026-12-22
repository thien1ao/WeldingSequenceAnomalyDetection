import hydra
from omegaconf import DictConfig, OmegaConf

from src.evaluation.evaluation import run_experiment


@hydra.main(config_path="config", config_name="config", version_base="1.3")
def main(cfg: DictConfig):
    cfg = OmegaConf.to_container(cfg, resolve=True)

    run_experiment(cfg)


if __name__ == "__main__":
    main()
