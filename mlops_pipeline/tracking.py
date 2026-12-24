"""Suivi des expériences avec MLflow."""
import os

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature

EXPERIMENT = "breast-cancer-wdbc"
DEFAULT_URI = "sqlite:///mlflow.db"


def setup():
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_URI))
    mlflow.set_experiment(EXPERIMENT)


def log_training(model, metadata, X_train):
    """Enregistre un entraînement et retourne l'identifiant du run."""
    setup()
    with mlflow.start_run(run_name="ann") as run:
        mlflow.log_params({**metadata["best_params"], "n_train": len(X_train)})
        mlflow.log_params({f"threshold_{k}": round(v, 4) for k, v in metadata["thresholds"].items()})
        mlflow.log_metric("cv_log_loss", metadata["cv_log_loss"])
        mlflow.set_tag("data_sha256", metadata["data_sha256"])
        mlflow.sklearn.log_model(
            model, name="model", serialization_format="cloudpickle",
            signature=infer_signature(X_train, model.predict(X_train)))
        return run.info.run_id


def log_evaluation(run_id, metrics, accepted, reports):
    """Ajoute l'évaluation au run d'entraînement (nouveau run s'il est introuvable)."""
    setup()
    try:
        mlflow.get_run(run_id)
    except MlflowException:
        run_id = None
    with mlflow.start_run(run_id=run_id, run_name=None if run_id else "evaluation"):
        mlflow.log_metrics(metrics)
        mlflow.set_tag("quality_gate", "accepted" if accepted else "rejected")
        for path in reports:
            mlflow.log_artifact(path)
