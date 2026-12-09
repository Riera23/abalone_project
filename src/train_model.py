import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parents[1]
SEMILLA = 42
TEST_SIZE = 0.2


def argumentos():
    parser = argparse.ArgumentParser(description="Entrena un modelo para predecir la edad de los abalones.")
    parser.add_argument("--version", default="v1")
    parser.add_argument("--algorithm", choices=["random_forest", "gradient_boosting"], default="random_forest")
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument("--min-samples-leaf", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    return parser.parse_args()


def main():
    args = argumentos()
    datos = pd.read_csv(RAIZ / "data" / "processed" / "abalone_clean.csv")

    # rings no se usa como predictor: age se calcula a partir de rings.
    X = datos.drop(columns=["age", "rings"])
    y = datos["age"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=SEMILLA)

    numericas = [c for c in X.columns if not c.startswith("sex_")]
    if args.algorithm == "random_forest":
        modelo = RandomForestRegressor(n_estimators=args.n_estimators, max_depth=args.max_depth,
                                       min_samples_leaf=args.min_samples_leaf, random_state=SEMILLA, n_jobs=-1)
        hiperparametros = {"algorithm": "RandomForestRegressor", "n_estimators": args.n_estimators,
                           "max_depth": args.max_depth, "min_samples_leaf": args.min_samples_leaf}
    else:
        modelo = GradientBoostingRegressor(n_estimators=args.n_estimators, max_depth=args.max_depth or 3,
                                           min_samples_leaf=args.min_samples_leaf, learning_rate=args.learning_rate,
                                           random_state=SEMILLA)
        hiperparametros = {"algorithm": "GradientBoostingRegressor", "n_estimators": args.n_estimators,
                           "max_depth": args.max_depth or 3, "min_samples_leaf": args.min_samples_leaf,
                           "learning_rate": args.learning_rate}
    pipeline = Pipeline([
        ("escalado", ColumnTransformer([("num", StandardScaler(), numericas)], remainder="passthrough")),
        ("modelo", modelo),
    ])
    pipeline.fit(X_train, y_train)
    prediccion = pipeline.predict(X_test)
    metricas = {
        "MAE": round(float(mean_absolute_error(y_test, prediccion)), 4),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_test, prediccion))), 4),
        "R2": round(float(r2_score(y_test, prediccion)), 4),
    }

    (RAIZ / "models").mkdir(exist_ok=True)
    joblib.dump(pipeline, RAIZ / "models" / f"model_{args.version}.pkl", compress=3)

    (RAIZ / "results").mkdir(exist_ok=True)
    resultado = {"version": args.version, "metrics": metricas, "hyperparameters": hiperparametros,
                 "random_state": SEMILLA, "test_size": TEST_SIZE,
                 "train_rows": len(X_train), "test_rows": len(X_test)}
    (RAIZ / "results" / f"metrics_{args.version}.json").write_text(json.dumps(resultado, indent=2) + "\n", encoding="utf-8")

    log = RAIZ / "results" / "experiments_log.csv"
    nuevo = not log.exists()
    ahora = datetime.now().isoformat(timespec="seconds")
    with log.open("a", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo)
        if nuevo:
            escritor.writerow(["experiment_id", "datetime", "model_version", "hyperparameters", "MAE", "RMSE", "R2"])
        escritor.writerow([f"exp_{args.version}", ahora, args.version, json.dumps(hiperparametros),
                           metricas["MAE"], metricas["RMSE"], metricas["R2"]])
    print(f"{args.version}: {metricas}")


if __name__ == "__main__":
    main()
