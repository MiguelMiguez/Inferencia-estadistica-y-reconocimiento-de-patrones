"""Analisis reproducible del segundo parcial de Inferencia Estadistica."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


BASE = Path(__file__).resolve().parent
GRAFICOS = BASE / "graficos"
RESULTADOS = BASE / "resultados"
GRAFICOS.mkdir(exist_ok=True)
RESULTADOS.mkdir(exist_ok=True)
SEMILLA = 42

plt.rcParams.update({"figure.dpi": 120, "axes.grid": True, "grid.alpha": 0.2})


def guardar(fig, nombre):
    fig.tight_layout()
    fig.savefig(GRAFICOS / nombre, bbox_inches="tight")
    plt.close(fig)


def codo(x, y):
    """Distancia maxima a la recta entre los extremos, con ejes normalizados."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        raise ValueError("No se puede calcular el codo con una curva constante.")
    xn = (x - x.min()) / np.ptp(x)
    yn = (y - y.min()) / np.ptp(y)
    return int(np.argmax(np.abs(yn - (yn[0] + (yn[-1] - yn[0]) * xn))))


def perfil(datos, etiquetas, variables, nombre, categoria=None):
    tabla = datos[variables].copy()
    tabla.insert(0, "cluster", etiquetas)
    resumen = tabla.groupby("cluster").agg(["size", "mean", "median"])
    resumen.columns = [f"{col}_{metrica}" for col, metrica in resumen.columns]
    if categoria:
        tabla[categoria] = datos[categoria]
        proporciones = pd.crosstab(tabla["cluster"], tabla[categoria], normalize="index") * 100
        proporciones.columns = [f"{categoria}_{col}_pct" for col in proporciones.columns]
        resumen = resumen.join(proporciones)
    resumen.to_csv(RESULTADOS / f"{nombre}_perfiles.csv", encoding="utf-8-sig")
    print(f"\nPERFILES {nombre}\n{resumen.to_string(float_format=lambda n: f'{n:.2f}')}", flush=True)


def dispersion(ax, xy, etiquetas, titulo, ejes=("PC1", "PC2")):
    etiquetas = np.asarray(etiquetas)
    for grupo in sorted(np.unique(etiquetas)):
        mascara = etiquetas == grupo
        ax.scatter(
            xy[mascara, 0], xy[mascara, 1], s=12, alpha=0.65,
            label="Ruido (-1)" if grupo == -1 else f"Grupo {grupo}",
            color="black" if grupo == -1 else None,
        )
    ax.set(title=titulo, xlabel=ejes[0], ylabel=ejes[1])
    ax.legend(fontsize=7, loc="best")


CALIDAD = []


def limpiar(datos, nombre):
    """Elimina columnas totalmente vacías y filas con nulos; conserva duplicados."""
    vacias = [c for c in datos.columns if datos[c].isna().all()]
    sin_columnas = datos.drop(columns=vacias)
    nulos = int(sin_columnas.isna().sum().sum())
    limpio = sin_columnas.dropna().reset_index(drop=True)
    registro = {
        "base": nombre,
        "filas_originales": len(datos),
        "columnas_originales": datos.shape[1],
        "columnas_vacias_eliminadas": len(vacias),
        "celdas_nulas_restantes": nulos,
        "filas_eliminadas_por_nulos": len(datos) - len(limpio),
        "duplicados_conservados": int(limpio.duplicated().sum()),
        "filas_finales": len(limpio),
        "columnas_finales": limpio.shape[1],
    }
    CALIDAD.append(registro)
    print(f"CALIDAD {nombre}: {registro} columnas vacías={vacias}", flush=True)
    return limpio


def graficar_calidad():
    tabla = pd.DataFrame(CALIDAD).set_index("base")
    metricas = ["columnas_vacias_eliminadas", "filas_eliminadas_por_nulos", "duplicados_conservados"]
    titulos = ["Columnas vacías eliminadas", "Filas eliminadas por nulos", "Duplicados conservados"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for ax, metrica, titulo in zip(axes, metricas, titulos):
        valores = tabla[metrica]
        ax.bar(valores.index, valores.values, color=["#C0392B" if v else "#27AE60" for v in valores])
        for i, v in enumerate(valores.values):
            ax.text(i, v, str(v), ha="center", va="bottom")
        ax.set_title(titulo)
        ax.set_ylim(0, max(1, valores.max()) * 1.2)
        ax.tick_params(axis="x", rotation=15)
    fig.suptitle("Control de calidad (verde = sin cambios)")
    guardar(fig, "00_control_calidad.png")


def analizar_balanceo(bases):
    fig, axes = plt.subplots(1, len(bases), figsize=(6 * len(bases), 4))
    filas = []
    for ax, (nombre, (datos, columna)) in zip(np.atleast_1d(axes), bases.items()):
        conteo = datos[columna].value_counts()
        razon = conteo.max() / conteo.min()
        ax.bar(conteo.index, conteo.values, color=plt.get_cmap("tab10").colors[:len(conteo)])
        ax.axhline(len(datos) / len(conteo), color="black", linestyle="--", label="Reparto equilibrado")
        for i, v in enumerate(conteo.values):
            ax.text(i, v, f"{v}\n({v / len(datos):.1%})", ha="center", va="bottom", fontsize=8)
        ax.set(title=f"{nombre}: {columna} (razón {razon:.1f} : 1)", ylabel="Cantidad")
        ax.set_ylim(0, conteo.max() * 1.25)
        ax.legend(loc="upper right", fontsize=8)
        for categoria, cantidad in conteo.items():
            filas.append({"base": nombre, "variable": columna, "categoria": categoria,
                          "cantidad": cantidad, "porcentaje": cantidad / len(datos), "razon_max_min": razon})
        print(f"BALANCEO {nombre} {columna}: {conteo.to_dict()} razón={razon:.2f}", flush=True)
    pd.DataFrame(filas).to_csv(RESULTADOS / "balanceo.csv", index=False, encoding="utf-8-sig")
    fig.suptitle("Distribución de variables categóricas (descriptiva, no se remuestrea)")
    guardar(fig, "00_balanceo.png")


def analizar_kmeans(datos, variables, nombre, logaritmo=False, categoria=None):
    valores = datos[variables].to_numpy(dtype=float)
    if not np.isfinite(valores).all():
        raise ValueError(f"{nombre}: las variables contienen valores faltantes o no finitos")
    if logaritmo:
        if (valores < 0).any():
            raise ValueError(f"{nombre}: no se puede aplicar log1p a recuentos negativos")
        valores = np.log1p(valores)
    escalados = StandardScaler().fit_transform(valores)
    pca = PCA(n_components=0.95, svd_solver="full")
    reducidos = pca.fit_transform(escalados)
    proyeccion = PCA(n_components=2).fit_transform(escalados)
    varianza = PCA().fit(escalados).explained_variance_ratio_
    pd.DataFrame({
        "componente": np.arange(1, len(varianza) + 1),
        "varianza": varianza,
        "acumulada": np.cumsum(varianza),
    }).to_csv(RESULTADOS / f"{nombre}_pca_varianza.csv", index=False)
    pd.DataFrame(pca.components_.T, index=variables,
                 columns=[f"PC{i + 1}" for i in range(pca.n_components_)]).to_csv(
        RESULTADOS / f"{nombre}_pca_cargas.csv", encoding="utf-8-sig"
    )

    espacios = [("original", escalados), ("pca", reducidos)]
    if pca.n_components_ == escalados.shape[1] and escalados.shape[1] > 2:
        espacios.append(("pca_2", proyeccion))
    fig, axes = plt.subplots(1, len(espacios), figsize=(6 * len(espacios), 4))
    fig_puntos, axes_puntos = plt.subplots(1, len(espacios), figsize=(6 * len(espacios), 5))
    modelos = {}
    filas = []
    for ax, ax_puntos, (espacio, matriz) in zip(axes, axes_puntos, espacios):
        candidatos = []
        for k in range(1, 11):
            modelo = KMeans(n_clusters=k, n_init=20, random_state=SEMILLA).fit(matriz)
            silueta = (
                silhouette_score(matriz, modelo.labels_, sample_size=min(1200, len(matriz)),
                                 random_state=SEMILLA)
                if k > 1 else np.nan
            )
            candidatos.append((k, modelo, silueta))
            filas.append({"espacio": espacio, "k": k, "inercia": modelo.inertia_, "silueta": silueta})
        inercias = [modelo.inertia_ for _, modelo, _ in candidatos]
        indice = codo(range(1, 11), inercias)
        k, modelo, silueta = candidatos[indice]
        modelos[espacio] = (modelo.labels_, matriz)
        ax.plot(range(1, 11), inercias, marker="o")
        ax.axvline(k, color="red", linestyle="--", label=f"Codo: k={k}")
        ax.set(title=espacio.upper(), xlabel="Número de grupos (k)", ylabel="Inercia")
        ax.legend()
        dispersion(ax_puntos, proyeccion, modelo.labels_, f"{espacio.upper()}: k={k}")
        perfil(datos, modelo.labels_, variables, f"{nombre}_kmeans_{espacio}", categoria)
        print(f"KMEANS {nombre} {espacio}: k={k}, inercia={modelo.inertia_:.3f}, "
              f"silueta={silueta:.3f}, tamaños={np.bincount(modelo.labels_).tolist()}", flush=True)
    pd.DataFrame(filas).to_csv(RESULTADOS / f"{nombre}_kmeans_busqueda.csv", index=False)
    fig.suptitle(f"{nombre}: método del codo")
    guardar(fig, f"{nombre}_codo.png")
    fig_puntos.suptitle(f"{nombre}: grupos proyectados en PC1 y PC2")
    guardar(fig_puntos, f"{nombre}_kmeans.png")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(range(1, len(varianza) + 1), varianza * 100, label="Individual")
    ax.plot(range(1, len(varianza) + 1), np.cumsum(varianza) * 100,
            marker="o", color="darkorange", label="Acumulada")
    ax.axhline(95, color="red", linestyle="--", label="95%")
    ax.set(title=f"{nombre}: varianza explicada por PCA", xlabel="Componente", ylabel="Varianza (%)")
    ax.legend()
    guardar(fig, f"{nombre}_pca.png")
    etiquetas = datos.copy()
    for espacio, (labels, _) in modelos.items():
        etiquetas[f"kmeans_{espacio}"] = labels
    etiquetas.to_csv(RESULTADOS / f"{nombre}_kmeans_etiquetas.csv", index=False, encoding="utf-8-sig")
    print(f"PCA {nombre}: componentes={pca.n_components_}, "
          f"varianza={pca.explained_variance_ratio_.sum():.4f}, "
          f"componentes_individuales={varianza.tolist()}", flush=True)
    print(f"ARI KMEANS {nombre}: "
          f"{adjusted_rand_score(modelos['original'][0], modelos['pca'][0]):.4f}", flush=True)
    if "pca_2" in modelos:
        print(f"ARI KMEANS {nombre} PCA_2: "
              f"{adjusted_rand_score(modelos['original'][0], modelos['pca_2'][0]):.4f}", flush=True)
    return modelos


def analizar_dbscan(datos, variables, nombre, categoria=None):
    valores = datos[variables].to_numpy(dtype=float)
    if not np.isfinite(valores).all():
        raise ValueError(f"{nombre}: las variables contienen valores faltantes o no finitos")
    matriz = StandardScaler().fit_transform(valores)
    filas = []
    curvas = {}
    for minimo in [4, 5, 8, 10, 15]:
        distancias = NearestNeighbors(n_neighbors=minimo).fit(matriz).kneighbors(matriz)[0][:, -1]
        ordenadas = np.sort(distancias)
        curvas[minimo] = ordenadas
        epsilons = np.unique(np.r_[np.quantile(ordenadas, np.arange(0.60, 0.981, 0.02)),
                                    ordenadas[codo(np.arange(len(ordenadas)), ordenadas)]])
        for eps in epsilons:
            etiquetas = DBSCAN(eps=float(eps), min_samples=minimo).fit_predict(matriz)
            asignados = etiquetas != -1
            grupos = len(set(etiquetas[asignados]))
            ruido = 1 - asignados.mean()
            silueta = (
                silhouette_score(matriz[asignados], etiquetas[asignados])
                if 2 <= grupos < asignados.sum() else np.nan
            )
            filas.append({"min_samples": minimo, "eps": eps, "grupos": grupos,
                          "ruido": ruido, "silueta_sin_ruido": silueta})
    busqueda = pd.DataFrame(filas)
    validos = busqueda[(busqueda["grupos"] >= 2) & (busqueda["ruido"] <= 0.30)
                       & busqueda["silueta_sin_ruido"].notna()]
    if validos.empty:
        raise ValueError(f"{nombre}: ningun candidato cumple 2 grupos y ruido <= 30%")
    mejor = validos.sort_values(
        ["silueta_sin_ruido", "ruido", "min_samples", "eps"],
        ascending=[False, True, True, True],
    ).iloc[0]
    minimo, eps = int(mejor["min_samples"]), float(mejor["eps"])
    etiquetas = DBSCAN(eps=eps, min_samples=minimo).fit_predict(matriz)
    busqueda.to_csv(RESULTADOS / f"{nombre}_dbscan_busqueda.csv", index=False)
    perfil(datos, etiquetas, variables, f"{nombre}_dbscan", categoria)
    print(f"DBSCAN {nombre}: min_samples={minimo}, eps={eps:.5f}, "
          f"grupos={int(mejor['grupos'])}, ruido={mejor['ruido']:.2%}, "
          f"silueta_sin_ruido={mejor['silueta_sin_ruido']:.4f}, "
          f"tamaños={pd.Series(etiquetas).value_counts().sort_index().to_dict()}", flush=True)
    print(f"DBSCAN {nombre} candidatos mejores:\n"
          f"{validos.sort_values('silueta_sin_ruido', ascending=False).head(8).to_string(index=False)}",
          flush=True)

    fig, ax = plt.subplots(figsize=(8, 4))
    for n, distancias in curvas.items():
        ax.plot(np.arange(1, len(distancias) + 1), distancias, label=f"min_samples={n}")
    ax.axhline(eps, color="red", linestyle="--", label=f"eps elegido={eps:.3f}")
    ax.set(title=f"{nombre}: distancias al vecino min_samples",
           xlabel="Observaciones ordenadas", ylabel="Distancia estandarizada")
    ax.legend(fontsize=8)
    guardar(fig, f"{nombre}_distancias.png")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for n, sub in busqueda.groupby("min_samples"):
        axes[0].plot(sub["eps"], sub["silueta_sin_ruido"], marker=".", label=f"N={n}")
        axes[1].plot(sub["eps"], sub["ruido"] * 100, marker=".", label=f"N={n}")
    for ax in axes:
        ax.axvline(eps, color="red", linestyle="--")
        ax.set_xlabel("eps")
        ax.legend(fontsize=7)
    axes[0].set_ylabel("Silueta (sin ruido)")
    axes[1].set_ylabel("Ruido (%)")
    axes[1].axhline(30, color="gray", linestyle=":")
    fig.suptitle(f"{nombre}: búsqueda de parámetros DBSCAN")
    guardar(fig, f"{nombre}_dbscan_busqueda.png")
    if len(variables) == 2:
        xy = datos[variables].to_numpy()
        ejes = variables
    else:
        xy = PCA(n_components=2).fit_transform(matriz)
        ejes = ("PC1", "PC2")
    fig, ax = plt.subplots(figsize=(7, 5))
    dispersion(ax, xy, etiquetas, f"{nombre}: DBSCAN", ejes)
    guardar(fig, f"{nombre}_dbscan.png")
    salida = datos.copy()
    salida["dbscan"] = etiquetas
    salida.to_csv(RESULTADOS / f"{nombre}_dbscan_etiquetas.csv", index=False, encoding="utf-8-sig")
    return etiquetas, matriz


def main():
    ruta = BASE / "bases de datos"
    social = pd.read_csv(ruta / "kmeans.csv")
    peso = pd.read_csv(ruta / "dbscan.csv")
    clientes = pd.read_csv(ruta / "dbscan y kmeans.csv")
    social = limpiar(social, "publicaciones")
    peso = limpiar(peso, "peso_altura")
    clientes = limpiar(clientes, "clientes")
    pd.DataFrame(CALIDAD).to_csv(RESULTADOS / "control_calidad.csv", index=False, encoding="utf-8-sig")
    graficar_calidad()
    analizar_balanceo({"publicaciones": (social, "status_type"), "clientes": (clientes, "Gender")})
    variables_social = ["num_comments", "num_shares", "num_likes", "num_loves",
                        "num_wows", "num_hahas", "num_sads", "num_angrys"]
    variables_cliente = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
    analizar_kmeans(social, variables_social, "publicaciones", logaritmo=True, categoria="status_type")
    analizar_dbscan(peso, ["Weight", "Height"], "peso_altura")
    modelos = analizar_kmeans(clientes, variables_cliente, "clientes", categoria="Gender")
    etiquetas_db, matriz = analizar_dbscan(clientes, variables_cliente, "clientes", categoria="Gender")
    mascara = etiquetas_db != -1
    silueta_db = silhouette_score(matriz[mascara], etiquetas_db[mascara])
    filas = []
    for espacio, (etiquetas, _) in modelos.items():
        ari = adjusted_rand_score(etiquetas[mascara], etiquetas_db[mascara])
        tabla = pd.crosstab(etiquetas, etiquetas_db, rownames=[f"kmeans_{espacio}"],
                            colnames=["dbscan"])
        tabla.to_csv(RESULTADOS / f"clientes_comparacion_{espacio}.csv")
        silueta_comun = silhouette_score(matriz, etiquetas)
        silueta_mismos_clientes = silhouette_score(matriz[mascara], etiquetas[mascara])
        filas.append({"espacio": espacio, "ari_sin_ruido": ari,
                      "silueta_espacio_original": silueta_comun,
                      "silueta_kmeans_sin_ruido_dbscan": silueta_mismos_clientes,
                      "silueta_dbscan_sin_ruido": silueta_db})
        print(f"COMPARACION clientes {espacio}: ARI sin ruido={ari:.4f}, "
              f"silueta en espacio original={silueta_comun:.4f}, "
              f"silueta mismos clientes={silueta_mismos_clientes:.4f}\n{tabla}", flush=True)
    pd.DataFrame(filas).to_csv(RESULTADOS / "clientes_comparacion_metricas.csv", index=False)
    proyeccion = PCA(n_components=2).fit_transform(matriz)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    dispersion(axes[0], proyeccion, modelos["original"][0], "K-means original")
    dispersion(axes[1], proyeccion, modelos["pca_2"][0], "K-means con PCA de 2 componentes")
    dispersion(axes[2], proyeccion, etiquetas_db, "DBSCAN")
    fig.suptitle("Clientes: comparación sobre la misma proyección PCA")
    guardar(fig, "clientes_comparacion.png")


if __name__ == "__main__":
    main()
