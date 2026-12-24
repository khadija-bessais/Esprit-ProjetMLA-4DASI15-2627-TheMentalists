"""Point d'entrée : exécute les étapes du pipeline, de la donnée au modèle évalué."""
import argparse
import os
import sys

import sklearn

from model_pipeline import (DATA_PATH, REPORTS_DIR, check_data_quality,
                            check_quality_gate, evaluate_model, explore_data,
                            file_sha256, load_data, load_model, prepare_data,
                            save_model, split_data, train_model)


def run_train(df, use_mlflow):
    X_train, _, y_train, _ = split_data(df)
    model, info = train_model(X_train, y_train)
    metadata = {
        **info,
        "features": X_train.columns.tolist(),
        "n_train": len(X_train),
        "data_sha256": file_sha256(DATA_PATH),
        "sklearn_version": sklearn.__version__,
        "mlflow_run_id": None,
    }
    if use_mlflow:
        import tracking
        metadata["mlflow_run_id"] = tracking.log_training(model, metadata, X_train)
    metadata = save_model(model, metadata)
    print("Modèle entraîné :", metadata["best_params"], "| version", metadata["model_sha256"][:12])


def run_evaluate(df, use_mlflow):
    """Retourne True si le modèle passe le contrôle de qualité."""
    model, metadata = load_model()
    if metadata["data_sha256"] != file_sha256(DATA_PATH):
        sys.exit("Les données ont changé depuis l'entraînement : relancez --step train")
    _, X_test, _, y_test = split_data(df)
    metrics = evaluate_model(model, X_test, y_test, metadata["thresholds"])
    for key, value in metrics.items():
        print(f"{key:26s}: {value}")
    failures = check_quality_gate(metrics)
    if use_mlflow:
        import tracking
        tracking.log_evaluation(
            metadata["mlflow_run_id"], metrics, not failures,
            [os.path.join(REPORTS_DIR, name) for name in ("metrics.json", "confusion_matrix.png")])
    print("Contrôle de qualité : " + ("refusé, " + ", ".join(failures) if failures else "accepté"))
    return not failures


def main():
    parser = argparse.ArgumentParser(description="Pipeline MLOps - Breast Cancer WDBC")
    parser.add_argument("--step", required=True,
                        choices=["load", "check", "explore", "prepare", "train", "evaluate", "all"],
                        help="Étape à exécuter")
    parser.add_argument("--no-mlflow", action="store_true", help="Ne pas enregistrer dans MLflow")
    args = parser.parse_args()

    df = load_data()

    if args.step in ("load", "all"):
        print("Données chargées :", df.shape)
    if args.step in ("check", "all"):
        check_data_quality(df)
    if args.step in ("explore", "all"):
        explore_data(df)
    if args.step in ("prepare", "all"):
        X_scaled, y, _ = prepare_data(df)
        print("Données préparées :", X_scaled.shape, "| cible :", y.shape)
    if args.step in ("train", "all"):
        run_train(df, not args.no_mlflow)
    if args.step in ("evaluate", "all"):
        if not run_evaluate(df, not args.no_mlflow):
            sys.exit(1)


if __name__ == "__main__":
    main()
