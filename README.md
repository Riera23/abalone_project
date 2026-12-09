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
