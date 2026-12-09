import hashlib
import json
from datetime import date
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
ORIGEN = RAIZ / "data" / "raw" / "abalone_raw.csv"
DESTINO = RAIZ / "data" / "processed" / "abalone_clean.csv"
LOG = RAIZ / "data" / "data_log.json"

# El archivo de UCI no trae encabezado.
COLUMNAS = ["sex", "length", "diameter", "height", "whole_weight",
            "shucked_weight", "viscera_weight", "shell_weight", "rings"]
ALTURA_MAXIMA = 0.4


def main():
    datos = pd.read_csv(ORIGEN, header=None, names=COLUMNAS)
    filas_origen = len(datos)

    datos["age"] = datos["rings"] + 1.5

    # Una altura nula o mayor a 0,4 (80 mm) es un error de medición.
    invalidos = (datos["height"] <= 0) | (datos["height"] > ALTURA_MAXIMA)
    datos = datos[~invalidos].reset_index(drop=True)

    datos = pd.get_dummies(datos, columns=["sex"], prefix="sex", dtype=int)

    DESTINO.parent.mkdir(parents=True, exist_ok=True)
    datos.to_csv(DESTINO, index=False)

    registro = {
        "version": "v1",
        "created_at": date.today().isoformat(),
        "script": "src/preprocess.py",
        "source": "data/raw/abalone_raw.csv",
        "source_sha256": hashlib.sha256(ORIGEN.read_bytes()).hexdigest(),
        "source_columns": COLUMNAS,
        "output": "data/processed/abalone_clean.csv",
        "transformations": [
            "added derived feature 'age = rings + 1.5'",
            f"removed {int(invalidos.sum())} rows with height <= 0 or height > {ALTURA_MAXIMA}",
            "encoded sex with one-hot encoding (sex_F, sex_I, sex_M)",
        ],
        "parameters": {"height_min_exclusive": 0, "height_max": ALTURA_MAXIMA},
        "rows": {"source": filas_origen, "output": len(datos)},
        "output_sha256": hashlib.sha256(DESTINO.read_bytes()).hexdigest(),
    }
    LOG.write_text(json.dumps(registro, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{filas_origen} filas leídas, {len(datos)} guardadas en {DESTINO.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
