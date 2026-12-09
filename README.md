# Abalone: proyecto reproducible

Modelo de regresión que estima la edad de los abalones (`age = rings + 1.5`) a partir de sus mediciones físicas. Está hecho sobre el dataset Abalone de UCI.

## Entorno

- Python 3.12.16.
- Dependencias con versiones fijas en `requirements.txt` (generado con `pip freeze`).

```bash
git clone https://github.com/Riera23/abalone_project.git
cd abalone_project
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Estructura

```
abalone_project/
├── data/
│   ├── raw/                 # datos originales, sin modificar
│   ├── processed/           # datos limpios
│   └── data_log.json        # registro de transformaciones
├── src/
│   ├── preprocess.py        # limpieza y transformaciones
│   └── train_model.py       # entrenamiento y evaluación
├── results/                 # métricas y registro de experimentos
├── models/                  # modelos serializados
├── .gitignore
├── requirements.txt
└── README.md
```

## Preprocesamiento

```bash
python src/preprocess.py
```

Lee `data/raw/abalone_raw.csv` (archivo de UCI sin encabezado) y genera `data/processed/abalone_clean.csv`:

- Calcula `age = rings + 1.5`.
- Elimina las filas con `height <= 0` o `height > 0.4`. Son 2 abalones con altura nula y 2 con alturas de 0,52 y 1,13 (104 y 226 mm), incompatibles con su largo y su peso; se consideran errores de medición.
- Codifica `sex` con one-hot (`sex_F`, `sex_I`, `sex_M`).

En este paso no se escala nada: el escalado se ajusta solo con los datos de entrenamiento, dentro del pipeline del modelo.

Cada ejecución registra en `data/data_log.json` la fecha, el archivo de origen y su SHA-256, las columnas asignadas, las transformaciones, los parámetros y las filas resultantes. El CSV procesado se versiona en el mismo commit que el código que lo genera.

## Entrenamiento y evaluación

```bash
python src/train_model.py --version v1
```

Divide los datos en entrenamiento y test (80/20, `random_state=42`) y entrena un `RandomForestRegressor` (`random_state=42`) dentro de un `Pipeline` que estandariza las variables numéricas con los datos de entrenamiento. `rings` no se usa como predictor porque `age` se calcula a partir de él.

Genera:
- `models/model_<version>.pkl`, guardado con `joblib.dump(..., compress=3)`.
- `results/metrics_<version>.json`, con MAE, RMSE, R², hiperparámetros y semilla.
- Una fila agregada en `results/experiments_log.csv`: id, fecha y hora, versión, hiperparámetros y métricas.

Opciones: `--algorithm {random_forest,gradient_boosting}`, `--n-estimators`, `--max-depth`, `--min-samples-leaf`, `--learning-rate`.

Experimentos:

```bash
python src/train_model.py --version v2 --n-estimators 500 --max-depth 12 --min-samples-leaf 3
python src/train_model.py --version v3 --algorithm gradient_boosting --n-estimators 300 --max-depth 3 --learning-rate 0.05
```

## Resultados

- v1: Random Forest (300 árboles, sin límite de profundidad). Test: MAE 1.5514, RMSE 2.2400, R² 0.5813.
- v2: Random Forest (500 árboles, profundidad 12, min_samples_leaf 3). Test: MAE 1.5231, RMSE 2.2086, R² 0.5929.
- v3: Gradient Boosting (300 árboles, profundidad 3, learning rate 0,05). Test: MAE 1.5257, RMSE 2.2053, R² 0.5941.

## Resolución del conflicto

Al integrar `exp/otro-algoritmo` después de `exp/hiperparametros`, git marcó conflicto en `results/experiments_log.csv` y en la sección "Resultados" del README, porque las dos ramas habían agregado una línea al final de los mismos archivos. El contenido de los archivos en conflicto, con los marcadores `<<<<<<<`, `=======` y `>>>>>>>`, quedó guardado en `docs/conflicto_merge.txt`.

Criterio: los dos experimentos son válidos e independientes, así que no se descartó ninguno. Se conservaron las dos filas, ordenadas por versión (v1, v2, v3), y se eliminaron los marcadores.
