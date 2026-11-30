# %% [markdown]
# # Parcial - Clasificación de variedades de alubias secas (Dry Beans)
# Se corren todos los algoritmos sobre la base original (16 variables) y sobre su PCA,
# con limpieza previa, análisis de balanceo, matrices de confusión, métricas,
# fronteras de decisión y máquina de soporte vectorial.
# Gráficos en `graficos/` y resultados numéricos en `resultados/`.

# %% Librerías y configuración
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import (LinearDiscriminantAnalysis,
                                           QuadraticDiscriminantAnalysis)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, recall_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

BASE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DIR_GRAFICOS = BASE / "graficos"
DIR_RESULTADOS = BASE / "resultados"
DIR_GRAFICOS.mkdir(exist_ok=True)
DIR_RESULTADOS.mkdir(exist_ok=True)

SEMILLA = 42
OBJETIVO = "Class"
UMBRAL_VARIANZA_PCA = 0.95
COLORES = plt.get_cmap("tab10").colors[:7]

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})

pasos = []


def registrar(texto):
    pasos.append(texto)
    print(f"[Paso {len(pasos)}] {texto}")


def guardar(fig, nombre):
    fig.tight_layout()
    fig.savefig(DIR_GRAFICOS / nombre, bbox_inches="tight")
    plt.close(fig)


# %% Paso 1 - Carga de datos
crudos = pd.read_excel(BASE / "db" / "base de datos parcial.xlsx", sheet_name="Dry_Beans_Dataset")
crudos = crudos.rename(columns={"AspectRation": "AspectRatio", "roundness": "Roundness"})
VARIABLES = [c for c in crudos.columns if c != OBJETIVO]
registrar(f"Carga de la hoja 'Dry_Beans_Dataset': {crudos.shape[0]} filas x {crudos.shape[1]} columnas "
          f"({len(VARIABLES)} variables + clase).")

# %% Paso 2 - Control de calidad: nulos, valores inválidos y duplicados
datos = crudos.copy()
datos[OBJETIVO] = datos[OBJETIVO].astype(str).str.strip().str.upper()
datos[VARIABLES] = datos[VARIABLES].apply(pd.to_numeric, errors="coerce")

proporciones = ["Eccentricity", "Extent", "Solidity", "Roundness", "Compactness", "ShapeFactor4"]
chequeos = pd.Series({
    "Celdas vacías (NA)": int(crudos.isnull().sum().sum()),
    "Valores no numéricos": int(datos[VARIABLES].isnull().sum().sum() - crudos[VARIABLES].isnull().sum().sum()),
    "Clase vacía": int((datos[OBJETIVO].isin(["", "NAN"])).sum()),
    "Valores <= 0": int((datos[VARIABLES] <= 0).sum().sum()),
    "Proporciones fuera de [0, 1]": int(((datos[proporciones] < 0) | (datos[proporciones] > 1)).sum().sum()),
    "ConvexArea < Area": int((datos["ConvexArea"] < datos["Area"]).sum()),
    "Filas duplicadas": int(datos.duplicated().sum()),
})
print(chequeos)
chequeos.to_csv(DIR_RESULTADOS / "control_calidad.csv", header=["Cantidad"])

fig, ax = plt.subplots(figsize=(9, 4))
colores_chequeo = ["#C0392B" if v > 0 else "#27AE60" for v in chequeos]
ax.barh(chequeos.index, chequeos.values, color=colores_chequeo)
for i, v in enumerate(chequeos.values):
    ax.text(v + 0.5, i, str(v), va="center")
ax.invert_yaxis()
ax.set_xlabel("Cantidad detectada")
ax.set_title("Control de calidad de la base (verde = sin problemas)")
guardar(fig, "01_control_calidad.png")

n_antes = len(datos)
datos = datos.dropna().reset_index(drop=True)
registrar(
    f"Control de calidad: {chequeos['Celdas vacías (NA)']} valores faltantes, "
    f"{chequeos['Valores <= 0']} valores inválidos y {chequeos['Filas duplicadas']} filas duplicadas "
    f"(se conservan). Se eliminan {n_antes - len(datos)} filas; quedan {len(datos)}."
)

# %% Paso 3 - Análisis de valores atípicos (se informan, no se eliminan)
q1, q3 = datos[VARIABLES].quantile(0.25), datos[VARIABLES].quantile(0.75)
iqr = q3 - q1
atipicos = ((datos[VARIABLES] < q1 - 1.5 * iqr) | (datos[VARIABLES] > q3 + 1.5 * iqr))
atipicos_por_clase = atipicos.groupby(datos[OBJETIVO]).sum()
atipicos_por_clase.to_csv(DIR_RESULTADOS / "atipicos_por_clase.csv")
print("Atípicos (regla IQR) por variable:\n", atipicos.sum())

CLASES = sorted(datos[OBJETIVO].unique())
fig, axes = plt.subplots(4, 4, figsize=(16, 14))
for ax, var in zip(axes.ravel(), VARIABLES):
    bp = ax.boxplot([datos.loc[datos[OBJETIVO] == c, var] for c in CLASES], patch_artist=True,
                    flierprops={"markersize": 2})
    for caja, color in zip(bp["boxes"], COLORES):
        caja.set_facecolor(color)
        caja.set_alpha(0.6)
    ax.set_xticks(range(1, 8), [c[:4] for c in CLASES], fontsize=8)
    ax.set_title(var)
fig.suptitle("Distribución de cada variable por variedad (boxplots)")
guardar(fig, "03_boxplots_por_clase.png")
registrar(
    f"Atípicos (regla IQR): {int(atipicos.any(axis=1).sum())} filas tienen al menos un valor atípico. "
    f"No se eliminan: el {atipicos_por_clase.loc['BOMBAY'].max() / (datos[OBJETIVO] == 'BOMBAY').sum():.0%} "
    f"de los BOMBAY es 'atípico' en tamaño porque es una variedad grande, no un error de medición."
)

# %% Paso 4 - Codificación de la clase y análisis de balanceo
codificador = LabelEncoder().fit(CLASES)
X = datos[VARIABLES].to_numpy()
y = codificador.transform(datos[OBJETIVO])
conteo = pd.Series(np.bincount(y), index=CLASES)
ratio = conteo.max() / conteo.min()

fig, ax = plt.subplots(figsize=(9, 4))
orden = conteo.sort_values(ascending=False)
ax.bar(orden.index, orden.values, color=[COLORES[CLASES.index(c)] for c in orden.index])
for i, v in enumerate(orden.values):
    ax.text(i, v + 30, f"{v}\n({v / conteo.sum():.1%})", ha="center", fontsize=8)
ax.axhline(conteo.sum() / len(CLASES), ls="--", color="k", label="Reparto equilibrado")
ax.set_title(f"Distribución de variedades - razón de desbalance {ratio:.1f} : 1")
ax.set_ylabel("Cantidad de granos")
ax.set_ylim(0, orden.max() * 1.15)
ax.legend()
guardar(fig, "02_distribucion_clases.png")
registrar(
    f"Balanceo: la base está DESBALANCEADA. Clase mayor {conteo.idxmax()} ({conteo.max()}) y menor "
    f"{conteo.idxmin()} ({conteo.min()}): razón {ratio:.1f} a 1."
)

# %% Paso 5 - Correlación entre variables
corr = np.corrcoef(X, rowvar=False)
fig, ax = plt.subplots(figsize=(11, 9))
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(VARIABLES)), VARIABLES, rotation=90)
ax.set_yticks(range(len(VARIABLES)), VARIABLES)
for i in range(len(VARIABLES)):
    for j in range(len(VARIABLES)):
        ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=6.5)
ax.grid(False)
fig.colorbar(im)
ax.set_title("Matriz de correlación de las 16 variables")
guardar(fig, "04_correlacion.png")

pares_altos = [(VARIABLES[i], VARIABLES[j], corr[i, j]) for i in range(len(VARIABLES))
               for j in range(i + 1, len(VARIABLES)) if abs(corr[i, j]) > 0.9]
pd.DataFrame(pares_altos, columns=["Variable 1", "Variable 2", "r"]).round(3) \
    .sort_values("r", key=abs, ascending=False) \
    .to_csv(DIR_RESULTADOS / "correlaciones_altas.csv", index=False)
registrar(f"Correlación: {len(pares_altos)} pares de variables con |r| > 0,9 (alta redundancia).")

# %% Paso 6 - División entrenamiento / prueba
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=SEMILLA
)
registrar(f"División estratificada 70/30: {len(X_train)} granos de entrenamiento y {len(X_test)} de prueba.")

# %% Paso 7 - Estandarización
escalador = StandardScaler().fit(X_train)
X_train_esc = escalador.transform(X_train)
X_test_esc = escalador.transform(X_test)
registrar("Estandarización: media 0 y desvío 1 con los parámetros del entrenamiento.")

# %% Paso 8 - PCA
pca_completo = PCA().fit(X_train_esc)
var_exp = pca_completo.explained_variance_ratio_
var_acum = np.cumsum(var_exp)
N_COMP = int(np.searchsorted(var_acum, UMBRAL_VARIANZA_PCA) + 1)

fig, ax = plt.subplots(figsize=(10, 4.5))
pcs = [f"PC{i + 1}" for i in range(len(var_exp))]
ax.bar(pcs, var_exp * 100, color="#2E86C1", label="Individual")
ax.plot(pcs, var_acum * 100, "o-", color="#C0392B", label="Acumulada")
ax.axhline(UMBRAL_VARIANZA_PCA * 100, ls="--", color="gray", label=f"Umbral {UMBRAL_VARIANZA_PCA:.0%}")
ax.axvline(N_COMP - 1, ls=":", color="k")
for i in range(6):
    ax.text(i, var_exp[i] * 100 + 2, f"{var_exp[i]:.1%}", ha="center", fontsize=8)
ax.set_ylabel("% de varianza explicada")
ax.set_title(f"PCA: con {N_COMP} componentes se explica el {var_acum[N_COMP - 1]:.1%} de la varianza")
ax.legend(loc="center right")
guardar(fig, "05_pca_varianza.png")

cargas = pd.DataFrame(pca_completo.components_[:N_COMP].T, index=VARIABLES,
                      columns=pcs[:N_COMP])
cargas.round(4).to_csv(DIR_RESULTADOS / "pca_cargas.csv")
fig, ax = plt.subplots(figsize=(1.3 * N_COMP + 3, 8))
im = ax.imshow(cargas, cmap="coolwarm", vmin=-0.6, vmax=0.6, aspect="auto")
ax.set_xticks(range(N_COMP), cargas.columns)
ax.set_yticks(range(len(VARIABLES)), VARIABLES)
for i in range(len(VARIABLES)):
    for j in range(N_COMP):
        ax.text(j, i, f"{cargas.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
ax.grid(False)
fig.colorbar(im)
ax.set_title("Cargas de cada variable en los componentes principales")
guardar(fig, "06_pca_cargas.png")

pca = PCA(n_components=N_COMP).fit(X_train_esc)
Z_train = pca.transform(X_train_esc)
Z_test = pca.transform(X_test_esc)

rng = np.random.default_rng(SEMILLA)
muestra = rng.choice(len(Z_train), size=min(4000, len(Z_train)), replace=False)
fig, ax = plt.subplots(figsize=(10, 8))
for k, clase in enumerate(CLASES):
    m = muestra[y_train[muestra] == k]
    ax.scatter(Z_train[m, 0], Z_train[m, 1], s=6, alpha=0.5, color=COLORES[k], label=clase)
escala = 9
for i, var in enumerate(VARIABLES):
    ax.arrow(0, 0, cargas.iloc[i, 0] * escala, cargas.iloc[i, 1] * escala, color="k", alpha=0.7,
             width=0.01, head_width=0.12)
    ax.text(cargas.iloc[i, 0] * escala * 1.12, cargas.iloc[i, 1] * escala * 1.12, var, fontsize=7.5)
ax.set_xlabel(f"PC1 ({var_exp[0]:.1%})")
ax.set_ylabel(f"PC2 ({var_exp[1]:.1%})")
ax.set_title("Biplot PCA (muestra de 4000 granos de entrenamiento)")
ax.legend(markerscale=3, fontsize=8)
guardar(fig, "07_pca_biplot.png")
registrar(
    f"PCA: PC1 {var_exp[0]:.1%}, PC2 {var_exp[1]:.1%}. Se conservan {N_COMP} componentes "
    f"({var_acum[N_COMP - 1]:.1%} de la varianza): de 16 variables correlacionadas a {N_COMP} no correlacionadas."
)


# %% Paso 9 - Balanceo del entrenamiento (sobremuestreo aleatorio)
def indices_balanceados(y_in, semilla=SEMILLA):
    """Índices que repiten al azar las clases minoritarias hasta igualar a la mayoritaria."""
    gen = np.random.default_rng(semilla)
    n_max = np.bincount(y_in).max()
    idx = []
    for k in np.unique(y_in):
        idx_k = np.flatnonzero(y_in == k)
        extra = gen.choice(idx_k, size=n_max - len(idx_k), replace=True)
        idx.append(np.concatenate([idx_k, extra]))
    return gen.permutation(np.concatenate(idx))


idx_bal = indices_balanceados(y_train)
y_train_bal = y_train[idx_bal]
ESPACIOS = {
    "Original (16 var.)": (X_train_esc[idx_bal], X_test_esc),
    f"PCA ({N_COMP} comp.)": (Z_train[idx_bal], Z_test),
}
antes, despues = np.bincount(y_train), np.bincount(y_train_bal)

fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), sharey=True)
for ax, cnt, titulo in zip(axes, [antes, despues], ["Antes del balanceo", "Después del balanceo"]):
    ax.bar(CLASES, cnt, color=COLORES)
    for i, v in enumerate(cnt):
        ax.text(i, v + 20, str(v), ha="center", fontsize=8)
    ax.set_title(f"{titulo} (entrenamiento, {cnt.sum()} granos)")
    ax.tick_params(axis="x", rotation=30)
axes[0].set_ylabel("Cantidad de granos")
guardar(fig, "08_balanceo.png")
registrar(
    f"Balanceo por sobremuestreo aleatorio SOLO en entrenamiento: de {antes.sum()} a {despues.sum()} granos "
    f"({despues[0]} por variedad). La prueba conserva la proporción real."
)

# %% Paso 10 - Entrenamiento de todos los algoritmos en ambos espacios
MODELOS = {
    "Bayes ingenuo": GaussianNB(),
    "LDA": LinearDiscriminantAnalysis(),
    # Sin regularización falla en la base original: covarianzas singulares por variables redundantes
    "QDA": QuadraticDiscriminantAnalysis(reg_param=0.01),
    "Regresión logística": LogisticRegression(max_iter=3000),
    "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
    "SVM lineal": SVC(kernel="linear", C=1.0),
    "SVM RBF": SVC(kernel="rbf", C=1.0, gamma="scale"),
}

entrenados, predicciones, tiempos = {}, {}, {}
for espacio, (Xtr, Xte) in ESPACIOS.items():
    for nombre, modelo in MODELOS.items():
        t0 = time.perf_counter()
        m = clone(modelo).fit(Xtr, y_train_bal)
        tiempos[(espacio, nombre)] = time.perf_counter() - t0
        entrenados[(espacio, nombre)] = m
        predicciones[(espacio, nombre)] = m.predict(Xte)
        print(f"  {espacio:<18} {nombre:<20} entrenado en {tiempos[(espacio, nombre)]:.1f} s")
registrar(f"Entrenamiento de {len(MODELOS)} algoritmos x {len(ESPACIOS)} espacios = "
          f"{len(MODELOS) * len(ESPACIOS)} modelos.")


# %% Paso 11 - Métricas (prueba + validación cruzada 5 folds)
def evaluar_fold(modelo, usar_pca, idx_tr, idx_va):
    esc = StandardScaler().fit(X[idx_tr])
    A_tr, A_va = esc.transform(X[idx_tr]), esc.transform(X[idx_va])
    if usar_pca:
        p = PCA(n_components=N_COMP).fit(A_tr)
        A_tr, A_va = p.transform(A_tr), p.transform(A_va)
    ib = indices_balanceados(y[idx_tr])
    pred = clone(modelo).fit(A_tr[ib], y[idx_tr][ib]).predict(A_va)
    return accuracy_score(y[idx_va], pred), f1_score(y[idx_va], pred, average="macro")


folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA).split(X, y))
filas = []
for espacio in ESPACIOS:
    for nombre, modelo in MODELOS.items():
        cv = np.array(Parallel(n_jobs=-1)(
            delayed(evaluar_fold)(modelo, espacio.startswith("PCA"), tr, va) for tr, va in folds
        ))
        pred = predicciones[(espacio, nombre)]
        filas.append({
            "Espacio": espacio,
            "Modelo": nombre,
            "Accuracy": accuracy_score(y_test, pred),
            "Accuracy balanceada": balanced_accuracy_score(y_test, pred),
            "Precision macro": classification_report(y_test, pred, output_dict=True)["macro avg"]["precision"],
            "Recall macro": recall_score(y_test, pred, average="macro"),
            "F1 macro": f1_score(y_test, pred, average="macro"),
            "CV accuracy (media)": cv[:, 0].mean(),
            "CV accuracy (desvío)": cv[:, 0].std(),
            "CV F1 macro (media)": cv[:, 1].mean(),
            "Tiempo entrenamiento (s)": tiempos[(espacio, nombre)],
        })
        print(f"  CV {espacio:<18} {nombre:<20} acc={cv[:, 0].mean():.4f}")
metricas = pd.DataFrame(filas)
metricas.round(4).to_csv(DIR_RESULTADOS / "metricas.csv", index=False)
print(metricas.round(4).to_string())

fig, axes = plt.subplots(1, 2, figsize=(16, 5.5), sharey=True)
pos = np.arange(len(MODELOS))
for ax, columna, titulo in zip(axes, ["Accuracy", "F1 macro"], ["Accuracy en prueba", "F1 macro en prueba"]):
    for d, (espacio, color) in enumerate(zip(ESPACIOS, ["#2E86C1", "#E67E22"])):
        valores = metricas.loc[metricas["Espacio"] == espacio, columna].to_numpy() * 100
        ax.bar(pos + (d - 0.5) * 0.4, valores, 0.4, color=color, label=espacio)
        for p, v in zip(pos, valores):
            ax.text(p + (d - 0.5) * 0.4, v + 0.3, f"{v:.1f}", ha="center", fontsize=7.5)
    ax.set_xticks(pos, MODELOS.keys(), rotation=20)
    ax.set_ylim(75, 100)
    ax.set_title(titulo)
    ax.legend(loc="lower right")
axes[0].set_ylabel("%")
fig.suptitle("Comparación de algoritmos: base original vs PCA")
guardar(fig, "09_comparacion_metricas.png")

fig, ax = plt.subplots(figsize=(12, 5))
for d, (espacio, color) in enumerate(zip(ESPACIOS, ["#2E86C1", "#E67E22"])):
    sub = metricas[metricas["Espacio"] == espacio]
    ax.errorbar(pos + (d - 0.5) * 0.2, sub["CV accuracy (media)"] * 100, yerr=sub["CV accuracy (desvío)"] * 100,
                fmt="o", capsize=5, color=color, label=espacio, markersize=8)
ax.set_xticks(pos, MODELOS.keys(), rotation=20)
ax.set_ylabel("Accuracy (%)")
ax.set_title("Validación cruzada estratificada (5 folds): media ± desvío")
ax.legend()
guardar(fig, "10_validacion_cruzada.png")
registrar("Métricas: accuracy, accuracy balanceada, precision, recall y F1 macro en prueba + "
          "validación cruzada de 5 folds (balanceo, escalado y PCA dentro de cada fold).")

# %% Paso 11b - Accuracy según la cantidad de componentes principales
Zc_train = pca_completo.transform(X_train_esc)[idx_bal]
Zc_test = pca_completo.transform(X_test_esc)
ks = np.arange(1, len(VARIABLES) + 1)
barrido = pd.DataFrame(index=ks, columns=list(MODELOS), dtype=float)
for nombre, modelo in MODELOS.items():
    for k in ks:
        m = clone(modelo).fit(Zc_train[:, :k], y_train_bal)
        barrido.loc[k, nombre] = accuracy_score(y_test, m.predict(Zc_test[:, :k]))
barrido.index.name = "Componentes"
barrido.round(4).to_csv(DIR_RESULTADOS / "accuracy_vs_componentes.csv")

fig, ax = plt.subplots(figsize=(12, 6))
for nombre in MODELOS:
    ax.plot(ks, barrido[nombre] * 100, "o-", markersize=4, label=nombre)
ax.axvline(N_COMP, ls="--", color="gray")
ax.text(N_COMP + 0.1, 72, f"{N_COMP} comp. = {var_acum[N_COMP - 1]:.0%} varianza", fontsize=9)
ax2 = ax.twinx()
ax2.plot(ks, var_acum * 100, ":", color="k", lw=1.5, label="Varianza acumulada")
ax2.set_ylabel("Varianza acumulada (%)")
ax2.grid(False)
ax.set_xticks(ks)
ax.set_xlabel("Cantidad de componentes principales utilizadas")
ax.set_ylabel("Accuracy en prueba (%)")
ax.set_ylim(70, 95)
ax.set_title("Accuracy de cada algoritmo según la cantidad de componentes del PCA")
ax.legend(loc="lower right", fontsize=8)
guardar(fig, "10b_accuracy_vs_componentes.png")
registrar("Barrido de PCA: accuracy de cada algoritmo usando de 1 a 16 componentes.")

# %% Paso 12 - Efecto del balanceo (mismos modelos entrenados sin balancear)
filas_bal = []
for nombre, modelo in MODELOS.items():
    pred_sin = clone(modelo).fit(X_train_esc, y_train).predict(X_test_esc)
    pred_con = predicciones[("Original (16 var.)", nombre)]
    rec_sin = recall_score(y_test, pred_sin, average=None)
    rec_con = recall_score(y_test, pred_con, average=None)
    filas_bal.append({
        "Modelo": nombre,
        "Accuracy sin balancear": accuracy_score(y_test, pred_sin),
        "Accuracy balanceando": accuracy_score(y_test, pred_con),
        "Acc. balanceada sin balancear": balanced_accuracy_score(y_test, pred_sin),
        "Acc. balanceada balanceando": balanced_accuracy_score(y_test, pred_con),
        "Recall mínimo sin balancear": rec_sin.min(),
        "Recall mínimo balanceando": rec_con.min(),
        **{f"Δ recall {c}": rc - rs for c, rs, rc in zip(CLASES, rec_sin, rec_con)},
    })
efecto_balanceo = pd.DataFrame(filas_bal).set_index("Modelo")
efecto_balanceo.round(4).to_csv(DIR_RESULTADOS / "efecto_balanceo.csv")
print(efecto_balanceo.round(4).to_string())

fig, axes = plt.subplots(1, 2, figsize=(16, 5))
ax = axes[0]
ax.bar(pos - 0.2, efecto_balanceo["Acc. balanceada sin balancear"] * 100, 0.4, label="Sin balancear",
       color="#95A5A6")
ax.bar(pos + 0.2, efecto_balanceo["Acc. balanceada balanceando"] * 100, 0.4, label="Balanceando",
       color="#27AE60")
ax.set_xticks(pos, MODELOS.keys(), rotation=20)
ax.set_ylim(80, 100)
ax.set_ylabel("Accuracy balanceada (%)")
ax.set_title("Accuracy balanceada con y sin balanceo (base original)")
ax.legend()
delta = efecto_balanceo[[f"Δ recall {c}" for c in CLASES]].to_numpy() * 100
ax = axes[1]
im = ax.imshow(delta, cmap="RdYlGn", vmin=-6, vmax=6, aspect="auto")
ax.set_xticks(range(len(CLASES)), CLASES, rotation=30)
ax.set_yticks(range(len(MODELOS)), MODELOS.keys())
for i in range(delta.shape[0]):
    for j in range(delta.shape[1]):
        ax.text(j, i, f"{delta[i, j]:+.1f}", ha="center", va="center", fontsize=8)
ax.grid(False)
fig.colorbar(im, ax=ax, label="puntos porcentuales")
ax.set_title("Cambio en el recall por variedad al balancear")
guardar(fig, "11_efecto_balanceo.png")
registrar("Efecto del balanceo: se comparan los modelos entrenados con y sin sobremuestreo.")


# %% Paso 13 - Matrices de confusión y descripción de errores
def describir_errores(titulo, cm):
    total, aciertos = cm.sum(), np.trace(cm)
    recall = np.diag(cm) / cm.sum(axis=1)
    lineas = [f"{titulo}: {aciertos}/{total} aciertos ({aciertos / total:.2%}), {total - aciertos} errores."]
    peores = np.argsort(recall)[:2]
    lineas.append("  Variedades con menor recall: "
                  + ", ".join(f"{CLASES[k]} ({recall[k]:.1%})" for k in peores))
    confusiones = sorted(((cm[i, j], i, j) for i in range(len(CLASES)) for j in range(len(CLASES))
                          if i != j and cm[i, j] > 0), reverse=True)
    lineas.append("  Principales confusiones (real -> predicho):")
    for c, i, j in confusiones[:4]:
        lineas.append(f"   - {c} {CLASES[i]} clasificados como {CLASES[j]} "
                      f"({c / cm[i].sum():.1%} de los {CLASES[i]}).")
    return "\n".join(lineas)


textos = []
matrices = {}
for espacio in ESPACIOS:
    fig, axes = plt.subplots(2, 4, figsize=(24, 12))
    for ax, nombre in zip(axes.ravel(), MODELOS):
        pred = predicciones[(espacio, nombre)]
        cm = confusion_matrix(y_test, pred)
        matrices[(espacio, nombre)] = cm
        ConfusionMatrixDisplay(cm, display_labels=CLASES).plot(ax=ax, cmap="Blues", colorbar=False,
                                                               values_format="d", xticks_rotation=45)
        ax.set_title(f"{nombre}\naccuracy = {accuracy_score(y_test, pred):.2%}")
        ax.grid(False)
        textos.append(describir_errores(f"[{espacio}] {nombre}", cm))
        textos.append(classification_report(y_test, pred, target_names=CLASES, digits=3))
    axes[1, 3].axis("off")
    axes[1, 3].text(0.05, 0.5, "Filas = variedad real\nColumnas = variedad predicha\n\n"
                    "Diagonal = aciertos\nFuera de la diagonal = errores",
                    fontsize=14, va="center")
    fig.suptitle(f"Matrices de confusión en prueba - {espacio}", fontsize=16)
    sufijo = "original" if espacio.startswith("Original") else "pca"
    guardar(fig, f"12_matrices_confusion_{sufijo}.png")
(DIR_RESULTADOS / "errores_matriz_confusion.txt").write_text("\n".join(textos), encoding="utf-8")

mejor = metricas.sort_values("CV accuracy (media)", ascending=False).iloc[0]
cm_mejor = matrices[(mejor["Espacio"], mejor["Modelo"])]
fig, ax = plt.subplots(figsize=(9, 8))
ConfusionMatrixDisplay(cm_mejor / cm_mejor.sum(axis=1, keepdims=True), display_labels=CLASES).plot(
    ax=ax, cmap="Blues", values_format=".1%", xticks_rotation=45)
ax.grid(False)
ax.set_title(f"Mejor modelo: {mejor['Modelo']} ({mejor['Espacio']})\n"
             "matriz normalizada por fila (cada fila suma 100% = recall)")
guardar(fig, "13_matriz_confusion_mejor_normalizada.png")
registrar(f"Matrices de confusión de los {len(matrices)} modelos; errores descriptos en "
          f"resultados/errores_matriz_confusion.txt. Mejor modelo por CV: {mejor['Modelo']} ({mejor['Espacio']}).")

# %% Paso 14 - Cómo "ve" los datos cada algoritmo
nb = entrenados[("Original (16 var.)", "Bayes ingenuo")]
Xb_tr = ESPACIOS["Original (16 var.)"][0]
fig, axes = plt.subplots(4, 4, figsize=(18, 14))
for v, (ax, var) in enumerate(zip(axes.ravel(), VARIABLES)):
    lim = np.percentile(Xb_tr[:, v], [0.5, 99.5])
    grilla = np.linspace(lim[0] - 0.5, lim[1] + 0.5, 300)
    for k, clase in enumerate(CLASES):
        mu, var_k = nb.theta_[k, v], nb.var_[k, v]
        ax.plot(grilla, np.exp(-(grilla - mu) ** 2 / (2 * var_k)) / np.sqrt(2 * np.pi * var_k),
                color=COLORES[k], lw=1.8, label=clase)
    ax.set_title(var, fontsize=10)
axes[0, 0].legend(fontsize=7)
fig.suptitle("Bayes ingenuo: normal estimada por variable (estandarizada) y variedad")
guardar(fig, "14_bayes_densidades.png")

lda = entrenados[("Original (16 var.)", "LDA")]
L_test = lda.transform(X_test_esc)
fig, ax = plt.subplots(figsize=(10, 8))
for k, clase in enumerate(CLASES):
    ax.scatter(L_test[y_test == k, 0], L_test[y_test == k, 1], s=6, alpha=0.5, color=COLORES[k], label=clase)
ax.set_xlabel(f"LD1 ({lda.explained_variance_ratio_[0]:.1%} de la separación)")
ax.set_ylabel(f"LD2 ({lda.explained_variance_ratio_[1]:.1%} de la separación)")
ax.set_title("LDA: proyección del conjunto de prueba sobre los 2 primeros ejes discriminantes")
ax.legend(markerscale=3)
guardar(fig, "15_lda_proyeccion.png")

fig, ax = plt.subplots(figsize=(10, 8))
for k, clase in enumerate(CLASES):
    ax.scatter(Z_test[y_test == k, 0], Z_test[y_test == k, 1], s=6, alpha=0.5, color=COLORES[k], label=clase)
ax.set_xlabel(f"PC1 ({var_exp[0]:.1%} de la varianza)")
ax.set_ylabel(f"PC2 ({var_exp[1]:.1%} de la varianza)")
ax.set_title("PCA: proyección del conjunto de prueba sobre PC1 y PC2")
ax.legend(markerscale=3)
guardar(fig, "16_pca_proyeccion.png")
registrar(f"Interpretación: LDA concentra el {lda.explained_variance_ratio_[:2].sum():.1%} de la separación "
          f"en 2 ejes, PCA el {var_exp[:2].sum():.1%} de la varianza en 2 componentes.")

# %% Paso 15 - Fronteras de decisión en el plano PC1-PC2
P_train = Z_train[idx_bal, :2]
P_test = Z_test[:, :2]
lim_x = np.percentile(P_test[:, 0], [0.5, 99.5]) + np.array([-0.8, 0.8])
lim_y = np.percentile(P_test[:, 1], [0.5, 99.5]) + np.array([-0.8, 0.8])
xx, yy = np.meshgrid(np.linspace(*lim_x, 300), np.linspace(*lim_y, 300))
malla = np.c_[xx.ravel(), yy.ravel()]
muestra_test = rng.choice(len(P_test), size=1500, replace=False)


def dibujar_frontera(ax, modelo, titulo, vectores_soporte=False):
    zona = modelo.predict(malla).reshape(xx.shape)
    ax.contourf(xx, yy, zona, levels=np.arange(-0.5, len(CLASES)), colors=COLORES, alpha=0.25)
    ax.contour(xx, yy, zona, levels=np.arange(0.5, len(CLASES) - 1), colors="k", linewidths=0.6)
    for k, clase in enumerate(CLASES):
        m = muestra_test[y_test[muestra_test] == k]
        ax.scatter(P_test[m, 0], P_test[m, 1], s=7, color=COLORES[k], edgecolor="k", linewidths=0.2,
                   label=clase)
    if vectores_soporte:
        sv = modelo.support_vectors_
        ax.scatter(sv[:, 0], sv[:, 1], s=14, facecolors="none", edgecolors="k", linewidths=0.4,
                   alpha=0.5, label="Vector de soporte")
    acc = accuracy_score(y_test, modelo.predict(P_test))
    ax.set_xlim(lim_x)
    ax.set_ylim(lim_y)
    ax.set_title(f"{titulo}\naccuracy prueba (solo PC1-PC2) = {acc:.1%}")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    return acc


fig, axes = plt.subplots(2, 4, figsize=(26, 12))
acc_2d = {}
for ax, (nombre, modelo) in zip(axes.ravel(), MODELOS.items()):
    m2 = clone(modelo).fit(P_train, y_train_bal)
    acc_2d[nombre] = dibujar_frontera(ax, m2, nombre)
    print(f"  Frontera {nombre}: {acc_2d[nombre]:.4f}")
axes[1, 3].axis("off")
handles, labels = axes[0, 0].get_legend_handles_labels()
axes[1, 3].legend(handles, labels, loc="center", fontsize=14, markerscale=4, title="Variedad")
fig.suptitle("Fronteras de decisión en el plano PC1-PC2 (puntos = 1500 granos de prueba)", fontsize=16)
guardar(fig, "17_fronteras_decision.png")
pd.Series(acc_2d, name="Accuracy prueba 2D").round(4).to_csv(DIR_RESULTADOS / "accuracy_fronteras_2d.csv")
registrar("Fronteras de decisión: cada algoritmo se reentrena con PC1 y PC2 para poder dibujarlas.")

# %% Paso 16 - Máquina de soporte vectorial
fig, axes = plt.subplots(1, 2, figsize=(20, 8))
for ax, kernel in zip(axes, ["linear", "rbf"]):
    svm2 = SVC(kernel=kernel, C=1.0, gamma="scale").fit(P_train, y_train_bal)
    dibujar_frontera(ax, svm2, f"SVM kernel {kernel} - {len(svm2.support_vectors_)} vectores de soporte",
                     vectores_soporte=True)
axes[0].legend(markerscale=2.5, fontsize=8, loc="upper right")
fig.suptitle("Máquina de soporte vectorial multiclase en el plano PC1-PC2")
guardar(fig, "18_svm_multiclase.png")

fig, ax = plt.subplots(figsize=(11, 5))
for d, nombre in enumerate(["SVM lineal", "SVM RBF"]):
    n_sv = entrenados[("Original (16 var.)", nombre)].n_support_
    ax.bar(np.arange(len(CLASES)) + (d - 0.5) * 0.4, n_sv, 0.4, label=f"{nombre} (total {n_sv.sum()})")
    for i, v in enumerate(n_sv):
        ax.text(i + (d - 0.5) * 0.4, v + 15, str(v), ha="center", fontsize=8)
ax.set_xticks(range(len(CLASES)), CLASES)
ax.set_ylabel("Vectores de soporte")
ax.set_title(f"Vectores de soporte por variedad (base original, {len(y_train_bal)} granos de entrenamiento)")
ax.legend()
guardar(fig, "19_svm_vectores_soporte.png")

# Par de variedades más confundido por SVM lineal, para ver hiperplano y margen
cm_svm = matrices[("Original (16 var.)", "SVM lineal")]
mutua = cm_svm + cm_svm.T
np.fill_diagonal(mutua, 0)
a, b = np.unravel_index(np.argmax(mutua), mutua.shape)
par = np.isin(y_train, [a, b])
P_par = PCA(n_components=2).fit_transform(X_train_esc[par])
y_par = y_train[par]
sel = np.concatenate([rng.choice(np.flatnonzero(y_par == k), size=250, replace=False) for k in (a, b)])
svm_bin = SVC(kernel="linear", C=1.0, class_weight="balanced").fit(P_par, y_par)
xb, yb = np.meshgrid(np.linspace(*np.percentile(P_par[:, 0], [0.5, 99.5]), 300),
                     np.linspace(*np.percentile(P_par[:, 1], [0.5, 99.5]), 300))
dec = svm_bin.decision_function(np.c_[xb.ravel(), yb.ravel()]).reshape(xb.shape)
fig, ax = plt.subplots(figsize=(10, 8))
ax.contourf(xb, yb, dec > 0, levels=[-0.5, 0.5, 1.5], colors=[COLORES[a], COLORES[b]], alpha=0.15)
ax.contour(xb, yb, dec, levels=[-1, 0, 1], colors="k", linestyles=["--", "-", "--"])
for k in (a, b):
    m = sel[y_par[sel] == k]
    ax.scatter(P_par[m, 0], P_par[m, 1], s=14, color=COLORES[k], alpha=0.8, label=CLASES[k])
sv_sel = np.intersect1d(svm_bin.support_, sel)
ax.scatter(P_par[sv_sel, 0], P_par[sv_sel, 1], s=60, facecolors="none", edgecolors="k",
           label="Vectores de soporte")
ax.set_title(f"SVM lineal {CLASES[a]} vs {CLASES[b]} (par más confundido)\n"
             f"hiperplano (línea llena) y margen (punteadas) - {len(svm_bin.support_)} vectores de soporte "
             f"de {par.sum()} granos")
ax.set_xlabel("Componente 1 (PCA del par)")
ax.set_ylabel("Componente 2 (PCA del par)")
ax.legend()
guardar(fig, "20_svm_margen_binario.png")
registrar(f"SVM: fronteras multiclase (lineal y RBF), vectores de soporte por variedad y margen del par "
          f"más confundido ({CLASES[a]} vs {CLASES[b]}).")

# %% Registro final del paso a paso
(DIR_RESULTADOS / "paso_a_paso.txt").write_text(
    "\n".join(f"{i}. {p}" for i, p in enumerate(pasos, 1)), encoding="utf-8"
)
print("\nListo. Gráficos en", DIR_GRAFICOS, "y resultados en", DIR_RESULTADOS)
