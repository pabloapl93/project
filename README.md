# ML Challenge — Spaceship Titanic · Fases a–g + extra Kaggle

**Actividad:** ML Challenge en equipo (VAL_PGIA02_UA2_AA01) · **Máster en Inteligencia Artificial**  
**Challenge:** [Spaceship Titanic (Kaggle)](https://www.kaggle.com/competitions/spaceship-titanic)

Repositorio autocontenido con el trabajo del equipo: **Pablo Paez** (Fases **a y b**, README y estructura), **Yhania Lee** (Fase **c**, preprocesamiento), **Santiago Laverde** (Fases **d y e**, modelos e hiperparámetros) y **Angélica Grajales** (Fases **f y g**, evaluación y conclusiones). Incluye datos, notebooks, documentación, resultados, el modelo final entrenado, el extra de Kaggle y dependencias para ejecutarlo directamente. **Informe técnico final:** `docs/Informe_ML_Challenge_Spaceship_Titanic_LaTeX.pdf` (10 páginas, sin código y con el enlace público al repositorio).

## 1. Reparto del equipo

| Integrante | Responsabilidad | Estado |
|---|---|---|
| Pablo Paez | Fases **a y b**: definición del problema y EDA · README, estructura e integración del informe | **Completada** |
| Yhania Lee | Fase **c**: preprocesamiento con pipeline reproducible | **Completada** |
| Santiago Laverde | Fases **d y e**: modelos, comparativa e hiperparámetros | **Completada** |
| Angélica Grajales | Fases **f y g**: evaluación, errores, gráficos y conclusiones | **Completada** |

## 2. Datos y problema

- **Datos:** `train.csv` (8.693 × 14) es el único archivo usado para entrenar y evaluar. `test.csv` (4.277 × 13) se usa únicamente en el extra opcional de Kaggle (§10), tras entrenar y evaluar el modelo.
- **Target:** `Transported` — 4.378 `True` (50,36 %) y 4.315 `False` (49,64 %).
- **Problema:** clasificación binaria supervisada.
- **Métrica principal:** *accuracy*; complementarias: matriz de confusión, *precision*, *recall*, *F1* y *ROC-AUC*.
- **Validación:** split interno estratificado 80/20 y validación cruzada estratificada de 5 *folds*, con `SEED = 42`.

## 3. Estructura de la carpeta

```
project/
├── README.md
├── requirements.txt                  # dependencias para reproducir
├── data/
│   ├── raw/                          # train.csv, test.csv, sample_submission.csv
│   └── processed/                    # train_split.csv y val_split.csv (Fase c, sin transformar)
├── docs/
│   ├── fase_a_definicion.md          # Fase a: definición del problema
│   ├── Informe_ML_Challenge_Spaceship_Titanic_LaTeX.pdf # INFORME TÉCNICO FINAL (10 páginas)
│   ├── Informe_Tecnico_Parte_Persona1.docx/.pdf # Borrador: Fases a y b (Pablo Paez)
│   └── Informe_Kaggle_Resultados.docx/.pdf      # Anexo: extra Kaggle y score público
├── src/
│   ├── preprocessing.py              # Fase c: pipeline reutilizable
│   ├── predecir_test.py              # Extra Kaggle: predicción de test.csv → submission.csv
│   └── analisis_kaggle.py            # Extra Kaggle: figuras 19–20 y tablas p5_*
├── notebooks/
│   ├── 01_problema_y_eda.ipynb       # Fases a y b: notebook ejecutado (47 celdas)
│   ├── 02_preprocesamiento.ipynb     # Fase c: limpieza, pipeline y verificaciones
│   ├── 03_modelos_optimizacion.ipynb # Fases d y e: comparativa de modelos, hiperparámetros, modelo final
│   └── 04_evaluacion_conclusiones.ipynb  # Fases f y g: evaluación en validación, errores, conclusiones
└── results/
    ├── figures/                      # 20 figuras (01–07 EDA, 08–11 preprocesamiento, 12–18 modelado/evaluación, 19–20 Kaggle)
    ├── models/                       # p3_modelo_final.joblib (Pipeline completo entrenado)
    ├── tables/                       # tablas de EDA, p2_*, p3_*, p4_* y p5_* (Kaggle)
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

| `08_…` a `11_…` | Fase c: división estratificada, efecto de `log1p`, nulos antes y después, CV de modelos base. |
| `12_comparativa_modelos_base.png` | Fase d: acierto en validación cruzada de 9 modelos y sobreajuste (entrenamiento frente a validación). |
| `13_optimizacion_hiperparametros.png` | Fase e: acierto antes y después de optimizar los cuatro finalistas. |
| `14_curva_aprendizaje.png` | Fase e: curva de aprendizaje del modelo final. |
| `15_…` a `18_…` | Fases f y g: evaluación en validación, calibración, errores por segmento e importancia de variables. |
| `19_kaggle_comparativa_scores.png` | Extra Kaggle: rendimiento interno frente al score público (0,80149). |
| `20_kaggle_predicciones_test.png` | Extra Kaggle: diagnóstico de las predicciones sobre `test.csv`. |

**Tablas** (`results/tables/`): `resumen_columnas.csv`, `target_distribucion.csv`, `nulos_por_columna.csv`, `nulos_categoricas_vs_target.csv`, `numericas_resumen.csv`, `cardinalidad_variables.csv`, `tasa_target_categoricas.csv`, `numericas_por_target.csv`, `correlaciones_spearman_target.csv`, `pearson_vs_spearman_gastos.csv` y `handoff_fase_c.csv` (Fases a y b); `p2_*` (Fase c); `p3_*` (Fases d y e: `p3_comparativa_base`, `p3_optimizacion`, `p3_predicciones_cv` y `p3_handoff_fase_f`); `p4_*` (Fases f y g); `p5_*` (extra Kaggle: `p5_predicciones_test`, `p5_resumen_predicciones_test`, `p5_predicciones_por_segmento` y `p5_kaggle_resultados`).

## 4. Cómo reproducir

1. Desde la raíz del repositorio, instalar dependencias: `pip install -r requirements.txt` (pandas, numpy, matplotlib, scipy, scikit-learn, jupyterlab). El modelo guardado en `results/models/` se entrenó con scikit-learn 1.9.1 y Python 3.11 o superior; con otra versión puede dar avisos al cargarlo.
2. Abrir `notebooks/01_problema_y_eda.ipynb` y ejecutar todas las celdas, o desde la raíz:

   ```powershell
   jupyter nbconvert --to notebook --execute --inplace notebooks/01_problema_y_eda.ipynb
   jupyter nbconvert --to notebook --execute --inplace notebooks/02_preprocesamiento.ipynb
   jupyter nbconvert --to notebook --execute --inplace notebooks/03_modelos_optimizacion.ipynb
   jupyter nbconvert --to notebook --execute --inplace notebooks/04_evaluacion_conclusiones.ipynb
   ```

3. Para la Fase c, ejecutar también `notebooks/02_preprocesamiento.ipynb` (regenera `data/processed/`, tablas `p2_*` y figuras `08–11`; tarda ~10 s).
4. Para las Fases d y e, ejecutar `notebooks/03_modelos_optimizacion.ipynb` (tarda unos 5 a 10 minutos en un equipo de 2 núcleos, por las búsquedas de hiperparámetros). Regenera las tablas `p3_*`, las figuras 12 a 14 y el modelo `results/models/p3_modelo_final.joblib`.
5. Para las Fases f y g, ejecutar `notebooks/04_evaluacion_conclusiones.ipynb` (menos de un minuto). **Carga el modelo guardado por el notebook 03**, así que 03 debe ejecutarse antes si se quiere regenerar todo. Regenera las tablas `p4_*` y las figuras 15 a 18.
6. Orden completo: `01 → 02 → 03 → 04`. Los notebooks fijan `SEED = 42`, localizan los datos en `data/raw/` (funciona ejecutando desde la raíz o desde `notebooks/`) y regeneran figuras y tablas en `results/`.
7. Extra de Kaggle (ya realizado): `python src/predecir_test.py` genera `results/submissions/submission.csv` con el modelo guardado en `results/models/p3_modelo_final.joblib`; `python src/analisis_kaggle.py` regenera las figuras 19–20 y las tablas `p5_*`.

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

## 7. Fase c · Preprocesamiento (Yhania Lee)

**Código:** `src/preprocessing.py` · **Notebook:** `notebooks/02_preprocesamiento.ipynb`.

- **Limpieza:** 0 duplicados, sin valores imposibles; reglas de coherencia verificadas (ningún pasajero en criosueño ni menor de 13 años tiene gasto). No se elimina ninguna fila.
- **División:** 80/20 estratificada, `SEED = 42` → 6.954 filas de entrenamiento y 1.739 de validación (50,36 % / 50,37 % de `Transported`). Guardada **sin transformar** en `data/processed/`.
- **Pipeline** (`construir_preprocesador(escalar)`): `Cabin` → `Deck`/`CabinNum`/`Side` (`Deck = T` → `Otro`); categóricas con nulos a `Unknown` + *one-hot*; `Age` y `CabinNum` con mediana; gastos con mediana + `log1p` (asimetría ~6–8 → ~1,1–1,3); `RobustScaler` opcional. Salida: **33 columnas, 0 nulos**.
- **Anti-*leakage*:** todo dentro de un `Pipeline`; las medianas y categorías se aprenden solo con el conjunto de entrenamiento (verificado en el notebook).
- **Comprobación (CV estratificada de 5 *folds*, solo train):** Dummy 0,504 · regresión logística 0,777 ± 0,007 · *random forest* 0,799 ± 0,008 de *accuracy*. Son referencias para la Fase d, no resultados finales.
- **Traspaso a Santiago Laverde:** `results/tables/p2_handoff_fase_d.csv`.

```python
from src.preprocessing import cargar_y_dividir, construir_preprocesador
X_train, X_val, y_train, y_val = cargar_y_dividir()
pre = construir_preprocesador(escalar=True)   # True: lineales/SVM/KNN · False: árboles/boosting
```

## 8. Fases d y e · Modelos e hiperparámetros (Santiago Laverde)

**Notebook:** `notebooks/03_modelos_optimizacion.ipynb` · **Traspaso:** `results/tables/p3_handoff_fase_f.csv`.

- **Comparativa base:** 9 modelos de familias distintas (referencia, regresión logística, KNN, SVM RBF, árbol, random forest, extra trees, gradient boosting, HistGradientBoosting) con CV estratificada de 5 *folds* solo sobre `train_split`. Cuatro quedan casi empatados arriba (≈ 0,80–0,81 de *accuracy*); random forest y extra trees memorizan el entrenamiento (1,00).
- **Optimización:** búsqueda aleatoria (20 combinaciones por modelo) sobre los cuatro finalistas con los mismos *folds*, con rangos que limitan la complejidad. Las mejoras son pequeñas (+0,2 a +0,5 puntos, dentro del ruido entre *folds*).
- **Modelo final:** HistGradientBoosting optimizado, elegido solo por CV (0,811 ± 0,003; ROC-AUC 0,898). `val_split` no se usó. Guardado como `Pipeline` completo en `results/models/p3_modelo_final.joblib`, junto con las predicciones fuera de pliegue (`p3_predicciones_cv.csv`).

```python
import joblib
modelo = joblib.load("results/models/p3_modelo_final.joblib")   # recibe las columnas originales
```

## 9. Fases f y g · Evaluación y conclusiones (Angélica Grajales)

**Notebook:** `notebooks/04_evaluacion_conclusiones.ipynb` · **Tablas:** `results/tables/p4_*.csv`.

- **Evaluación única en `val_split`:** *accuracy* 0,817 (IC 95 % 0,798–0,833), frente a 0,811 en CV; ROC-AUC 0,908. Sin señales de sobreajuste.
- **Errores:** se concentran donde las clases están mezcladas (origen `Earth`, deck `G`, destino `PSO J318.5-22`, niños, filas con nulos). Las probabilidades están calibradas.
- **Variables:** `CryoSleep` es la más importante, seguida de los gastos y la cabina.
- **Conclusiones, limitaciones y mejoras:** ver la sección 4 del notebook.

## 10. Extra Kaggle · resultado

**Scripts:** `src/predecir_test.py` y `src/analisis_kaggle.py` · **Submission:** `results/submissions/submission.csv` · **Informe:** `docs/Informe_Kaggle_Resultados.docx/.pdf`.

- La submission (4.277 filas: **2.167 `True` / 50,67 %** y **2.110 `False` / 49,33 %**) fue aceptada por Kaggle (estado **Complete**) con **score público 0,80149** de accuracy.
- El score queda dentro del IC 95 % de la validación final (0,8171; 0,798–0,833) y a 1,56 puntos de ella, coherente también con la validación cruzada (0,811 ± 0,003).
- Se usó el pipeline entrenado solo con `train_split` (`results/models/p3_modelo_final.joblib`), sin reentrenar y sin usar `test.csv` ni el leaderboard para ajustar nada. Probabilidades en `results/tables/p5_predicciones_test.csv`.
- Detalle del análisis y del envío en `docs/Informe_Kaggle_Resultados.pdf`; resumen integrado en el informe final (§5.4 y Conclusiones).

## 11. Siguientes pasos y mejoras opcionales

1. **Variables de grupo** a partir de `PassengerId` (tamaño del grupo, viaja solo) y gasto total, que aportan información nueva.
2. **Combinar aprendizaje supervisado y no supervisado** (clustering sobre los gastos como variable extra) y apilar modelos.
3. **Refinar el pipeline** (gasto total, marca de gasto cero, imputación por reglas) y **reentrenar con `train + val`** (8.693 filas) para lanzar una submission candidata, comparando el score público sin iterar en exceso sobre él.
4. **Estado de la entrega:** informe técnico final (`docs/Informe_ML_Challenge_Spaceship_Titanic_LaTeX.pdf`, 10 páginas, 7 apartados, sin código y con enlace al repositorio) e informe del extra de Kaggle disponibles en `docs/`; repositorio público actualizado con todos los artefactos.

---

Datos de la competición [Spaceship Titanic](https://www.kaggle.com/competitions/spaceship-titanic) de Kaggle, usados con fines académicos.
