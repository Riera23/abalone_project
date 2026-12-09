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
