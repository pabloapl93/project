"""Extra Kaggle - Figuras y tablas de apoyo a partir de la submission y el score.

Requiere haber ejecutado antes src/predecir_test.py y el score público obtenido
en Kaggle (KAGGLE_SCORE). Genera:
    - results/figures/19_kaggle_comparativa_scores.png
    - results/figures/20_kaggle_predicciones_test.png
    - results/tables/p5_kaggle_resultados.csv
    - results/tables/p5_resumen_predicciones_test.csv
    - results/tables/p5_predicciones_por_segmento.csv
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
FIGURAS = RAIZ / "results" / "figures"
TABLAS = RAIZ / "results" / "tables"
TEST = RAIZ / "data" / "raw" / "test.csv"
PRED = TABLAS / "p5_predicciones_test.csv"

# Score público obtenido en Kaggle con submission.csv (22/12/2026)
KAGGLE_SCORE = 0.80149
AZUL, NARANJA, GRIS = "#2a6fbb", "#e08a1e", "#8a8f98"


def cargar_datos():
    test = pd.read_csv(TEST)
    pred = pd.read_csv(PRED)
    d = test.merge(pred, on="PassengerId", how="left", validate="one_to_one")
    assert len(d) == len(test) == 4277 and d["proba_transportado"].notna().all()
    d["Deck"] = d["Cabin"].str[0].fillna("Sin dato")
    d["gasto_total"] = d[["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]].sum(
        axis=1, min_count=1
    )
    d["tramo_gasto"] = pd.cut(
        d["gasto_total"], [-1, 0, 100, 1000, np.inf],
        labels=["0", "(0, 100]", "(100, 1000]", "> 1000"],
    )
    return test, pred, d


def fig_comparativa():
    fig, ax = plt.subplots(figsize=(9, 3.9))
    etiquetas = ["Dummy\n(clase mayoritaria)", "Regresión logística\n(CV)",
                 "HistGB\n(CV 5 pliegues)", "HistGB\nvalidación final", "HistGB\nKaggle (público)"]
    valores = [0.504, 0.777, 0.8110, 0.8171, KAGGLE_SCORE]
    colores = [GRIS, GRIS, AZUL, AZUL, NARANJA]
    y = np.arange(len(valores))[::-1]
    ax.barh(y, [v - 0.45 for v in valores], left=0.45, color=colores, height=0.58)
    # Barras de incertidumbre: CV ± 0.003 y validación IC 95 % bootstrap
    ax.errorbar([0.8110], [y[2]], xerr=[[0.003], [0.003]], fmt="none", ecolor="#12385f", capsize=4, lw=1.4)
    ax.errorbar([0.8171], [y[3]], xerr=[[0.8171 - 0.798], [0.833 - 0.8171]], fmt="none",
                ecolor="#12385f", capsize=4, lw=1.4)
    ax.axvline(0.8110, color=AZUL, ls=":", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels(etiquetas, fontsize=9)
    extremos_derechos = [0.504, 0.777, 0.814, 0.833, KAGGLE_SCORE]
    for yi, v, xd in zip(y, valores, extremos_derechos):
        ax.text(xd + 0.006, yi, f"{v:.4f}" if v == KAGGLE_SCORE else f"{v:.3f}",
                va="center", fontsize=9, fontweight="bold" if v == KAGGLE_SCORE else "normal")
    ax.set_xlim(0.45, 0.885)
    ax.set_xlabel("accuracy")
    ax.set_title("Rendimiento interno frente al score público en Kaggle", loc="left", fontsize=11.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    fig.savefig(FIGURAS / "19_kaggle_comparativa_scores.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_predicciones(d):
    fig, axs = plt.subplots(1, 3, figsize=(13.2, 3.8))

    ax = axs[0]
    ax.hist(d["proba_transportado"], bins=np.linspace(0, 1, 26), color=AZUL, edgecolor="white")
    ax.axvline(0.5, color=NARANJA, ls="--", lw=1.4)
    ax.text(0.515, ax.get_ylim()[1] * 0.92, "umbral 0,5", color=NARANJA, fontsize=8.5)
    ax.set_xlabel("probabilidad predicha de Transported")
    ax.set_ylabel("pasajeros")
    ax.set_title("Distribución de probabilidades (test)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axs[1]
    cryo = d["CryoSleep"].astype(object).fillna("Sin dato").astype(str)
    g = d.groupby(cryo)["Transported"].agg(["size", "mean"])
    orden = ["Sin dato", "True", "False"]
    g = g.reindex(orden)
    barras = ax.bar(["Sin dato", "True", "False"], g["mean"], color=["#c9d3e0", AZUL, GRIS], width=0.6)
    for b, (n, m) in zip(barras, g.itertuples(index=False)):
        ax.text(b.get_x() + b.get_width() / 2, m + 0.02, f"{m:.1%}\n(n={int(n)})", ha="center", fontsize=8.5)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("tasa predicha de Transported")
    ax.set_title("Por CryoSleep", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axs[2]
    g2 = d.groupby("tramo_gasto", observed=True)["Transported"].agg(["size", "mean"])
    barras = ax.bar(g2.index.astype(str), g2["mean"], color=AZUL, width=0.6)
    for b, (n, m) in zip(barras, g2.itertuples(index=False)):
        ax.text(b.get_x() + b.get_width() / 2, m + 0.02, f"{m:.1%}\n(n={n})", ha="center", fontsize=7.8)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("gasto total")
    ax.set_title("Por tramo de gasto", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    plt.setp(ax.get_xticklabels(), fontsize=8.5)

    plt.tight_layout()
    fig.savefig(FIGURAS / "20_kaggle_predicciones_test.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def tablas(test, d):
    conf = np.abs(d["proba_transportado"] - 0.5) >= 0.4
    resumen = pd.DataFrame([
        ("filas_test", len(d)),
        ("pred_true", int(d["Transported"].sum())),
        ("pred_true_pct", round(float(d["Transported"].mean()), 4)),
        ("pred_false", int((~d["Transported"]).sum())),
        ("pred_false_pct", round(float((~d["Transported"]).mean()), 4)),
        ("proba_media", round(float(d["proba_transportado"].mean()), 4)),
        ("n_confianza_mayor_80", int(conf.sum())),
        ("pct_confianza_mayor_80", round(float(conf.mean()), 4)),
        ("nulos_test_celdas", int(test.drop(columns="PassengerId").isna().sum().sum())),
        ("columnas_test_con_nulos", int((test.drop(columns="PassengerId").isna().sum() > 0).sum())),
    ], columns=["metrica", "valor"])
    resumen.to_csv(TABLAS / "p5_resumen_predicciones_test.csv", index=False)

    filas = []
    for var in ["CryoSleep", "HomePlanet", "Destination", "VIP"]:
        serie = d[var].astype(object).fillna("Sin dato").astype(str)
        g = d.groupby(serie)["Transported"].agg(["size", "mean"])
        for grupo, r in g.iterrows():
            filas.append({"variable": var, "grupo": grupo, "filas": int(r["size"]),
                          "tasa_predicha_transported": round(float(r["mean"]), 4)})
    for var in ["Deck", "tramo_gasto"]:
        g = d.groupby(var, observed=True)["Transported"].agg(["size", "mean"]) if var == "tramo_gasto" else \
            d.groupby(var)["Transported"].agg(["size", "mean"])
        for grupo, r in g.iterrows():
            filas.append({"variable": var, "grupo": str(grupo), "filas": int(r["size"]),
                          "tasa_predicha_transported": round(float(r["mean"]), 4)})
    pd.DataFrame(filas).to_csv(TABLAS / "p5_predicciones_por_segmento.csv", index=False)

    pd.DataFrame([{
        "archivo": "results/submissions/submission.csv",
        "fecha_envio": "2026-12-22",
        "estado": "Complete",
        "metrica": "accuracy (public leaderboard)",
        "score_publico": KAGGLE_SCORE,
        "modelo": "HistGradientBoosting optimizado",
        "entrenamiento": "train_split (6954 filas); sin reentrenar",
    }]).to_csv(TABLAS / "p5_kaggle_resultados.csv", index=False)


def main():
    test, pred, d = cargar_datos()
    fig_comparativa()
    fig_predicciones(d)
    tablas(test, d)
    print("Generadas figuras 19 y 20 y tablas p5_* en results/.")


if __name__ == "__main__":
    main()
