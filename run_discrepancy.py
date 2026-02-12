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

def simple_fit(
    X: pd.DataFrame,
    y: pd.Series,
    train_idxs: List[int],
    val_idxs: List[int],
    test_idxs: List[int],
    model,
    experiment
):
    """Training on a single train/val/test dataset split."""

    experiment.log_parameter("Train size", len(train_idxs))
    experiment.log_parameter("Val size", len(val_idxs))
    experiment.log_parameter("Test size", len(test_idxs))
    logger.info(f"Train size: {len(train_idxs)}")
    logger.info(f"Val size: {len(val_idxs)}")
    logger.info(f"Test size: {len(test_idxs)}")

    model.reset()
        
    model.reset_hyperparams()
    X_val, y_val = X.iloc[val_idxs], y.iloc[val_idxs]
    model.fit_hyperparameters(X_val, y_val, experiment=experiment, step="")

    X_train = model.transform(X.iloc[train_idxs].copy())
    X_val = model.transform(X.iloc[val_idxs].copy())

    y_train, y_val, y_test = (
        y.iloc[train_idxs].values.tolist(),
        y.iloc[val_idxs].values.tolist(),
        y.iloc[test_idxs].values.tolist(),
    )

    model.reset()
    X_train, X_val = model.fit(
        X_train, y_train, X_val, y_val, experiment=experiment, step=""
    )
    model.fit_threshold(X_val, y_val)
    X_test = model.transform(X.iloc[test_idxs].copy())
    
    y_pred_score = model.predict_score(X_test)
    roc_auc = roc_auc_score(y_test, y_pred_score)

    return model, roc_auc

@hydra.main(version_base=None, config_path="config", config_name="discrepancy")
def main(cfg: OmegaConf):
    hydra_cfg = HydraConfig.get()
    hydra_dir = Path(hydra_cfg.runtime.output_dir)
    logger.add(hydra_dir / "run_discrepancy.log", format="{message}")

    preprocess_name: str = hydra_cfg.runtime.choices["preprocess"]
    method_name: str = hydra_cfg.runtime.choices["method"]
    discrepancy_estimate_method: str = hydra_cfg.runtime.choices["discrepancy_estimate_method"]
    kernel: str = hydra_cfg.runtime.choices["kernel"]
    model_name: str = cfg["model_name"]
    transfer_names: list[str] = cfg["transfer_names"]
    experiment_name = f"{preprocess_name}_{method_name}_{model_name}_{discrepancy_estimate_method}"

    experiment = Experiment(
        api_key=os.getenv("COMET_API_KEY"),
        project_name=cfg.project_name,
    )

    # Set experiment name
    experiment.set_name(experiment_name)
    experiment.log_parameters(OmegaConf.to_container(cfg, resolve=True))
    experiment.log_parameters(
        {
            "preprocess_name": preprocess_name,
            "method_name": method_name,
            "model_name": model_name,
            "discrepancy_estimate_method": discrepancy_estimate_method
        }
    )
    dataset: HallucinationDetectionDataset = instantiate(cfg["preprocess"])
    # X, y, train_idxs, val_idxs, test_idxs = dataset.process()
    data_process = dataset.process()
    X = data_process[0]
    y = data_process[1]
    y = pd.Series(y)
    
    model: HallucinationDetectionMethod = instantiate(cfg["method"])
    
    try:
        experiment.add_tag(f"{kernel}")
        experiment.add_tag(f"{model.analysis_setting}")
        experiment.add_tag(f"{model.sites_selection_mode}")
        experiment.log_parameter("analysis_setting", model.analysis_setting)
        experiment.add_tag(model.discrepancy_estimate_method.discrepancy_type)
        experiment.add_tag(model.discrepancy_estimate_method.bootstrap_type)
        experiment.add_tag(f"{model.discrepancy_estimate_method.n_bootstrap_samples} b samples")
        experiment.add_tag(f"{model.discrepancy_estimate_method.weight_type} weight type")
        experiment.add_tag(f"{cfg.kernel.n_kernels} kernels")
        experiment.add_tag(f"{cfg.kernel.bandwidth_heuristic} heuristic")
        experiment.add_tag(f"{cfg.kernel.bandwidth_mode} mode")
        if model.discrepancy_estimate_method.weight_type == "ar":
            experiment.add_tag(f"{model.discrepancy_estimate_method.ar_effective_length} ar eff length")
        experiment.add_tag(f"{cfg.evaluation.val_size} val size")
        experiment.add_tag(f"{model.max_num_sites} max n sites")
        experiment.add_tag(f"{cfg.preprocess.n_unique_premise_train} tr prem")
        print("ADDED TAGS")
    except Exception as e:
        print(e)
        pass

    logger.info("Evaluation")
    if cfg.fit_mode == "simple":
        train_idxs = data_process[2]
        val_idxs = data_process[3]
        test_idxs = data_process[4]

        best_model, roc_auc = simple_fit(
            X=X,
            y=y,
            train_idxs=train_idxs,
            val_idxs=val_idxs,
            test_idxs=test_idxs,
            model=model,
            experiment=experiment
        )
        experiment.add_tag("simple fit")
    elif cfg.fit_mode == "cross-val":
        metrics, best_model = evaluate(
            model,
            X,
            y,
            tune_hyperparameters=True,
            experiment=experiment,
            **cfg["evaluation"],
        )
        experiment.add_tag("cross-val")
        
        table_str, raw_table = process_metrics(metrics, experiment, prefix=f"Main {preprocess_name}")
        logger.success(f"Results for cross validation on {dataset.__class__.__name__}")
        print(table_str)
        roc_auc = raw_table["roc_auc"].loc["test"]["mean"]
        
    experiment.log_metric("final_test_auroc", roc_auc)
    experiment.log_parameter("Best selected sites", best_model.analysis_sites)
    logger.info(f"Best selected sites: {best_model.analysis_sites}")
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
