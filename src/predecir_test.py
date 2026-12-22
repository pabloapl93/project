"""Extra Kaggle - Genera la submission de test.csv con el modelo final entrenado.

Uso desde la raíz del proyecto:
    python src/predecir_test.py

No reentrena: carga el Pipeline completo guardado en
results/models/p3_modelo_final.joblib (preprocesamiento + modelo) y predice
test.csv con el umbral 0,5. Guarda la submission en
results/submissions/submission.csv y las probabilidades en
results/tables/p5_predicciones_test.csv.
"""
from pathlib import Path
import sys

import joblib
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))  # para deserializar src.preprocessing.IngenieriaVariables

MODELO = RAIZ / "results" / "models" / "p3_modelo_final.joblib"
TEST = RAIZ / "data" / "raw" / "test.csv"
SAMPLE = RAIZ / "data" / "raw" / "sample_submission.csv"
SALIDA = RAIZ / "results" / "submissions" / "submission.csv"
TABLA = RAIZ / "results" / "tables" / "p5_predicciones_test.csv"
UMBRAL = 0.5

COLUMNAS_TEST = [
    "PassengerId", "HomePlanet", "CryoSleep", "Cabin", "Destination",
    "Age", "VIP", "RoomService", "FoodCourt", "ShoppingMall", "Spa",
    "VRDeck", "Name",
]


def main():
    modelo = joblib.load(MODELO)
    test = pd.read_csv(TEST)
    sample = pd.read_csv(SAMPLE)

    # Comprobaciones de integridad antes de predecir
    assert list(test.columns) == COLUMNAS_TEST, f"Columnas inesperadas: {list(test.columns)}"
    assert len(test) == 4277 and len(sample) == 4277
    assert test["PassengerId"].is_unique
    assert set(test["PassengerId"]) == set(sample["PassengerId"])
    assert list(modelo.classes_) == [0, 1]

    # Predicción con el Pipeline entrenado (recibe las columnas originales)
    proba = modelo.predict_proba(test)[:, 1]
    assert proba.shape == (len(test),) and pd.notna(proba).all()

    pred = (proba >= UMBRAL).astype(bool)
    tabla = pd.DataFrame({
        "PassengerId": test["PassengerId"],
        "proba_transportado": proba.round(4),
        "Transported": pred,
    })

    # Mismo orden de PassengerId que sample_submission.csv
    submission = (tabla.set_index("PassengerId")[["Transported"]]
                  .reindex(sample["PassengerId"]).reset_index())
    assert submission["PassengerId"].equals(sample["PassengerId"])
    assert submission["Transported"].notna().all()
    submission["Transported"] = submission["Transported"].astype(bool)

    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(SALIDA, index=False)
    tabla.to_csv(TABLA, index=False)

    n_true = int(pred.sum())
    print(f"Modelo: {type(modelo[-1]).__name__} entrenado (sin reentrenar)")
    print(f"Test: {len(test)} filas | Transported=True: {n_true} ({n_true / len(test):.2%})"
          f" | False: {len(test) - n_true} ({1 - n_true / len(test):.2%})")
    print(f"Submission guardada en: {SALIDA.relative_to(RAIZ)}")
    print(f"Probabilidades guardadas en: {TABLA.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
