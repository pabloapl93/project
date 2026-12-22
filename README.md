# ML Challenge — Spaceship Titanic · Fases a–g + extra Kaggle

**Actividad:** ML Challenge en equipo (VAL_PGIA02_UA2_AA01) · **Máster en Inteligencia Artificial**  
**Challenge:** [Spaceship Titanic (Kaggle)](https://www.kaggle.com/competitions/spaceship-titanic)

Carpeta **`Proyecto/` autocontenida** con las entregas de las **Personas 1–4** (Fases **a–g**, README, estructura, preprocesamiento, modelado, evaluación y conclusiones) y el **extra de Kaggle** (predicción de `test.csv` con el modelo final). Incluye datos, notebooks, documentación, resultados y dependencias para compartirla y ejecutarla directamente.

## 1. Reparto del equipo

| Persona | Responsabilidad | Estado |
|---|---|---|
| 1 | Fases **a y b**: definición del problema y EDA · README y estructura | **Completada** |
| 2 | Fase **c**: preprocesamiento con pipeline reproducible | **Completada** |
| 3 | Fases **d y e**: modelos, comparativa e hiperparámetros | **Completada** |
| 4 | Fases **f y g**: evaluación, errores, gráficos y conclusiones · extra Kaggle | **Completada** |

> Completar los nombres reales del equipo en el README final y en la sección 7 del informe.

## 2. Datos y problema

- **Datos:** `train.csv` (8.693 × 14) es el único archivo usado. `test.csv` queda reservado para un envío posterior al challenge, tras el entrenamiento.
- **Target:** `Transported` — 4.378 `True` (50,36 %) y 4.315 `False` (49,64 %).
- **Problema:** clasificación binaria supervisada.
- **Métrica principal:** *accuracy*; complementarias: matriz de confusión, *precision*, *recall*, *F1* y *ROC-AUC*.
- **Validación:** split interno estratificado 80/20 y validación cruzada estratificada de 5 *folds*, con `SEED = 42`.

## 3. Estructura de la carpeta

```
Proyecto/
├── README.md
├── requirements.txt                  # dependencias para reproducir
├── data/
│   ├── raw/                          # train.csv, test.csv, sample_submission.csv
│   └── processed/                    # train_split.csv y val_split.csv (Fase c, sin transformar)
├── docs/
│   ├── fase_a_definicion.md          # Fase a: definición del problema
│   ├── Informe_Tecnico_Parte_Persona1.docx/.pdf # Informe técnico: Fases a y b (Persona 1)
│   └── Informe_Kaggle_Resultados.docx/.pdf      # Anexo: extra Kaggle y score público
├── src/
│   ├── preprocessing.py              # Fase c: pipeline reutilizable
│   ├── predecir_test.py              # Extra Kaggle: predicción de test.csv → submission.csv
│   └── analisis_kaggle.py            # Extra Kaggle: figuras 19–20 y tablas p5_*
├── notebooks/
│   ├── 01_problema_y_eda.ipynb       # Fases a y b: definición, EDA y decisiones
│   ├── 02_preprocesamiento.ipynb     # Fase c: limpieza, pipeline y verificaciones
│   ├── 03_modelos_optimizacion.ipynb # Fases d y e: comparativa de modelos e hiperparámetros
│   └── 04_evaluacion_conclusiones.ipynb # Fases f y g: evaluación, errores y conclusiones
└── results/
    ├── figures/                      # 20 figuras (01–07 EDA, 08–11 preprocesamiento, 12–18 modelado/evaluación, 19–20 Kaggle)
    ├── tables/                       # tablas de EDA, p2_*, p3_*, p4_* y p5_* (Kaggle)
    ├── models/                       # p3_modelo_final.joblib (Pipeline completo entrenado)
    └── submissions/                  # submission.csv enviada a Kaggle
```

**Figuras**

| Archivo | Contenido |
|---|---|
| `01_target_distribucion.png` | Distribución de `Transported`. |
| `02_nulos_por_columna.png` | % de nulos por columna. |
| `03_nulos_categoricas_vs_target.png` | Nulos vs. categorías y tasa de `Transported` en las cuatro categóricas. |
| `04_numericas_distribuciones.png` | `Age` original y gastos tras `log1p`. |
| `05_tasa_target_categoricas.png` | Tasa de `Transported` por categoría (incluye `Deck` y `Side`). |
| `06_numericas_vs_target.png` | Tramos de edad y media de `log1p(gasto)` por categoría y clase. |
| `07_correlaciones_spearman.png` | Matriz de correlación de Spearman. |

**Tablas** (`results/tables/`): `resumen_columnas.csv`, `target_distribucion.csv`, `nulos_por_columna.csv`, `nulos_categoricas_vs_target.csv`, `numericas_resumen.csv`, `cardinalidad_variables.csv`, `tasa_target_categoricas.csv`, `numericas_por_target.csv`, `correlaciones_spearman_target.csv`, `pearson_vs_spearman_gastos.csv` y `handoff_fase_c.csv`.

## 4. Cómo reproducir

1. Instalar dependencias desde `Proyecto/`: `pip install -r requirements.txt` (pandas, numpy, matplotlib, scikit-learn, jupyterlab).
2. Ejecutar los notebooks **en orden** desde `Proyecto/` (regeneran `data/processed/`, figuras, tablas y el modelo):

   ```powershell
   jupyter nbconvert --to notebook --execute --inplace notebooks/01_problema_y_eda.ipynb
   jupyter nbconvert --to notebook --execute --inplace notebooks/02_preprocesamiento.ipynb
   jupyter nbconvert --to notebook --execute --inplace notebooks/03_modelos_optimizacion.ipynb
   jupyter nbconvert --to notebook --execute --inplace notebooks/04_evaluacion_conclusiones.ipynb
   ```

   Tiempos aproximados: `01` y `02` unos segundos; `03` ~6–8 min (búsqueda de hiperparámetros con CV); `04` ~1 min.
3. Para el **extra de Kaggle**, tras el paso anterior: `python src/predecir_test.py` (genera `results/submissions/submission.csv` a partir del modelo guardado).
4. Los notebooks fijan `SEED = 42`, localizan `train.csv` en `data/raw/` dentro de `Proyecto/` (funcionan ejecutando desde `Proyecto/` o desde `Proyecto/notebooks/`) y regeneran figuras y tablas en `results/`.

## 5. Resultados clave del EDA

- **Calidad:** 0 duplicados exactos, 2.324 celdas nulas (1,91 %) en 12 columnas (~2,1–2,5 % cada una); el 24,0 % de las filas (2.087) tiene al menos un nulo, sin patrón conjunto (correlación máxima 0,025).
- **Variable más fuerte:** `CryoSleep` — 81,8 % de `Transported` si `True` (n = 3.037) frente a 32,9 % si `False` (n = 5.439).
- **Nulos categóricos:** los nulos no se alinean con ninguna categoría (tasas 48,8–51,2 %) → categoría `"Unknown"`.
- **Gastos:** 62,6–65,9 % ceros, mediana 0 y asimetría 6,3–12,6; **no se eliminan filas**; `log1p` reduce la asimetría a 1,09–1,20 y los outliers IQR de ~21 % a 0–0,33 %. Los cinco gastos tienen patrones distintos (`FoodCourt` va en sentido contrario a `RoomService`/`Spa`/`VRDeck`) y entran por separado.
- **Edad no lineal:** 70,0 % de transporte en niños de 0–12 años (n = 806) frente a ~47–49 % en adultos; correlación lineal −0,07.
- **Cabina:** `Deck` B 73,4 % y C 68,0 % frente a E 35,7 %; `Side` S 55,5 % vs P 45,1 %; `CabinNum` correlación −0,05.

## 6. Decisiones para la Fase c

Detalle en `docs/fase_a_definicion.md` y `results/tables/handoff_fase_c.csv`.

- **Solo `train.csv`** para EDA, entrenamiento y evaluación.
- **Nulos categóricos** (`HomePlanet`, `CryoSleep`, `Destination`, `VIP`): categoría `"Unknown"` + one-hot con `handle_unknown="ignore"`.
- **Nulos numéricos** (`Age` y los cinco gastos): mediana dentro del `Pipeline`.
- **Gastos:** no eliminar filas; `log1p` a los cinco gastos; no aplicar `log1p` a `Age`.
- **Cabina:** derivar `Deck`, `CabinNum` y `Side`; agrupar cubiertas raras; descartar la cadena cruda.
- **Anti-leakage:** imputación, codificación, `log1p` y escalado dentro de un `Pipeline`/`ColumnTransformer` ajustado solo con el pliegue de entrenamiento. Escalado solo para modelos que lo requieran (p. ej., `RobustScaler` tras `log1p`).
- **Mejora opcional:** explorar PCA/clustering sobre los gastos como extra no supervisado.
- **Categóricas:** one-hot porque son variables nominales de baja cardinalidad (2–8 valores); así cada categoría tiene su propio efecto sin inventar un orden ni distancias con IDs numéricos. `CabinNum` se trata como numérica y las categorías raras (`Deck = T`) pueden agruparse.

## 7. Fase c · Preprocesamiento (Persona 2)

**Código:** `src/preprocessing.py` · **Notebook:** `notebooks/02_preprocesamiento.ipynb`.

- **Limpieza:** 0 duplicados, sin valores imposibles; reglas de coherencia verificadas (ningún pasajero en criosueño ni menor de 13 años tiene gasto). No se elimina ninguna fila.
- **División:** 80/20 estratificada, `SEED = 42` → 6.954 filas de entrenamiento y 1.739 de validación (50,36 % / 50,37 % de `Transported`). Guardada **sin transformar** en `data/processed/`.
- **Pipeline** (`construir_preprocesador(escalar)`): `Cabin` → `Deck`/`CabinNum`/`Side` (`Deck = T` → `Otro`); categóricas con nulos a `Unknown` + *one-hot*; `Age` y `CabinNum` con mediana; gastos con mediana + `log1p` (asimetría ~6–8 → ~1,1–1,3); `RobustScaler` opcional. Salida: **33 columnas, 0 nulos**.
- **Anti-*leakage*:** todo dentro de un `Pipeline`; las medianas y categorías se aprenden solo con el conjunto de entrenamiento (verificado en el notebook).
- **Comprobación (CV estratificada de 5 *folds*, solo train):** Dummy 0,504 · regresión logística 0,777 ± 0,007 · *random forest* 0,799 ± 0,008 de *accuracy*. Son referencias para la Fase d, no resultados finales.
- **Traspaso a la Persona 3:** `results/tables/p2_handoff_fase_d.csv`.

```python
from src.preprocessing import cargar_y_dividir, construir_preprocesador
X_train, X_val, y_train, y_val = cargar_y_dividir()
pre = construir_preprocesador(escalar=True)   # True: lineales/SVM/KNN · False: árboles/boosting
```

## 8. Modelado, evaluación y conclusiones (Fases d–g)

**Código:** `notebooks/03_modelos_optimizacion.ipynb` y `notebooks/04_evaluacion_conclusiones.ipynb` · **Modelo:** `results/models/p3_modelo_final.joblib`.

- **Comparativa (Fase d):** 9 modelos con CV estratificada de 5 *folds* sobre `train_split` (6.954 filas). Finalistas: HistGradientBoosting, GradientBoosting, Random forest y SVM RBF. `val_split` no se usa para elegir.
- **Optimización (Fase e):** `RandomizedSearchCV` (20 combinaciones × 4 modelos). Ganador: **HistGradientBoosting** optimizado (`learning_rate=0.1356`, `max_iter=400`, `max_leaf_nodes=8`, `max_depth=5`, `min_samples_leaf=80`, `l2_regularization=1.8275`): accuracy CV **0,811 ± 0,003**; brecha train-CV 0,061; curva de aprendizaje y predicciones *out-of-fold* en `results/tables/p3_*`.
- **Evaluación (Fase f):** evaluación única sobre `val_split` (1.739 filas): accuracy **0,8171** (IC 95 % bootstrap 0,798–0,833), precision 0,8170, recall 0,8208, F1 0,8189, ROC-AUC **0,9083**, Brier 0,121. Matriz de confusión, ROC, precisión-recall, calibración, errores por segmento, errores de alta confianza e importancia por permutación en figuras `15–18` y tablas `p4_*`.
- **Conclusiones (Fase g):** en `notebooks/04_evaluacion_conclusiones.ipynb` §4 (qué funcionó, qué no, limitaciones y mejoras).

## 9. Extra Kaggle · Resultados

**Scripts:** `src/predecir_test.py` y `src/analisis_kaggle.py` · **Submission:** `results/submissions/submission.csv` · **Informe:** `docs/Informe_Kaggle_Resultados.docx/.pdf`.

- **Resultado en Kaggle:** submission aceptada (estado **Complete**) con **score público 0,80149** de accuracy (22/12/2026), coherente con la validación interna (0,8171; IC 95 % 0,798–0,833) y la CV (0,811 ± 0,003).
- Carga el **Pipeline completo entrenado** (`p3_modelo_final.joblib`, entrenado solo con `train_split`; no se reentrena ni se usa `test.csv` para ajustar nada) y predice `data/raw/test.csv` con umbral 0,5.
- Comprueba columnas, 4.277 filas, `PassengerId` únicos y que la submission tenga exactamente los mismos IDs y orden que `data/raw/sample_submission.csv`.
- Predicciones: **2.167 `True` (50,67 %)** y **2.110 `False` (49,33 %)**, coherente con el ~50 % de `Transported` en entrenamiento.
- Reproducir: `python src/predecir_test.py` (genera la submission) y `python src/analisis_kaggle.py` (genera figuras `19–20` y tablas `p5_*`).

**Cómo enviarla a Kaggle** (haber aceptado antes las reglas de la competición):

- **Web:** [Spaceship Titanic](https://www.kaggle.com/competitions/spaceship-titanic) → pestaña *Submit Predictions* → subir `results/submissions/submission.csv`.
- **API:** `pip install kaggle`, guardar el token en `%USERPROFILE%\.kaggle\kaggle.json` y ejecutar:

  ```powershell
  kaggle competitions submit -c spaceship-titanic -f results/submissions/submission.csv -m "HistGradientBoosting optimizado (train_split)"
  ```

## 10. Siguientes pasos

1. **Equipo:** completar los nombres reales del equipo en el README y en los informes Word, unir las partes del informe técnico y exportarlo a PDF (8–12 páginas, sin código, con enlace al repositorio).
2. **Informe técnico:** `docs/Informe_Tecnico_Parte_Persona1.docx` cubre las Fases a y b (Persona 1); `docs/Informe_Kaggle_Resultados.docx` recoge el extra de Kaggle y el score 0,80149.
3. **Opcional (mejoras):** reentrenar con `train + val` antes de generar una submission candidata, explorar clustering/PCA sobre gastos (no supervisado) y variables de grupo por `PassengerId`.

---

Datos de la competición [Spaceship Titanic](https://www.kaggle.com/competitions/spaceship-titanic) de Kaggle, usados con fines académicos.
