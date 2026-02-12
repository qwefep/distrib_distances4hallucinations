import os
from itertools import product
from pathlib import Path
from typing import List
import hydra
import yaml
from comet_ml import Experiment
from dotenv import load_dotenv
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from loguru import logger
from omegaconf import OmegaConf
from sklearn.metrics import roc_auc_score
import pandas as pd

from src.evaluation import evaluate
from src.evaluation.process_metrics import process_metrics
from src.methods.hallucination_detection_abc import HallucinationDetectionMethod, T
from src.preprocess.dataset_abc import HallucinationDetectionDataset

load_dotenv()

@hydra.main(version_base=None, config_path="config", config_name="master")
def main(cfg: OmegaConf):
    hydra_cfg = HydraConfig.get()
    hydra_dir = Path(hydra_cfg.runtime.output_dir)
    logger.add(hydra_dir / "run_discrepancy.log", format="{message}")

    preprocess_name: str = hydra_cfg.runtime.choices["preprocess"]
    method_name: str = hydra_cfg.runtime.choices["method"]
    model_name: str = cfg["model_name"]
    transfer_names: list[str] = cfg["transfer_names"]
    experiment_name = f"baseline_{preprocess_name}_{method_name}_{model_name}"

    experiment = Experiment(
        api_key=os.getenv("COMET_API_KEY"),
        project_name=cfg.project_name,
    )

    # Set experiment name
    experiment.set_name(experiment_name)
    experiment.log_parameters(OmegaConf.to_container(cfg, resolve=True))
    
    dataset: HallucinationDetectionDataset = instantiate(cfg["preprocess"])
    # X, y, train_idxs, val_idxs, test_idxs = dataset.process()
    data_process = dataset.process()
    X = data_process[0]
    y = data_process[1]
    y = pd.Series(y)
    
    model: HallucinationDetectionMethod = instantiate(cfg["method"])
    
    experiment.add_tag("baseline")

    logger.info("Evaluation")
    metrics, best_model = evaluate(
        model,
        X,
        y,
        tune_hyperparameters=True,
        experiment=experiment,
        **cfg["evaluation"],
    )
    
    table_str, raw_table = process_metrics(metrics, experiment, prefix=f"Main {preprocess_name}")
    logger.success(f"Results for cross validation on {dataset.__class__.__name__}")
    print(table_str)
    roc_auc = raw_table["roc_auc"].loc["test"]["mean"]
        
    experiment.log_metric("final_test_auroc", roc_auc)
    logger.info(f"final_test_auroc: {roc_auc}")
    logger.info("Transfering model on another dataset")
    for transfer_name in transfer_names:
        if transfer_name != preprocess_name:
            with open(f"config/transfer/{transfer_name}.yaml") as f:
                transfer_cfg = yaml.load(f, Loader=yaml.FullLoader)
            transfer_cfg["model_name"] = model_name
            transfer_dataset: HallucinationDetectionDataset = instantiate(transfer_cfg)
            data_process = transfer_dataset.process()
            X = data_process[0]
            y = data_process[1]

            metrics, _ = evaluate(
                best_model,
                X,
                y,
                tune_hyperparameters=False,
                pretrained=True,
                save_best_model=False,
                experiment=experiment,
                **cfg["evaluation"],
            )

            table_str, raw_table = process_metrics(metrics, experiment, prefix=f"Transfer {transfer_name}")
            logger.success(
                f"Transfer for {transfer_name} on {transfer_dataset.model_name} model"
            )
            experiment.log_metric(
                f"Transfer {transfer_name}_roc_auc", raw_table["roc_auc"].loc["test"]["mean"]
            )
            print(table_str)

    experiment.end()


if __name__ == "__main__":
    main()
