# Parcial 2: análisis de agrupamiento con K-means y DBSCAN

**Materia:** Inferencia Estadística  
**Bases:** [bases de datos/](bases%20de%20datos/)  
**Código:** [analisis_clustering.py](analisis_clustering.py)  
**Gráficos:** [graficos/](graficos/)  
**Resultados numéricos y etiquetas:** [resultados/](resultados/)

---

## 1. Objetivo y resumen

Se analizaron tres bases sin una clase conocida a predecir:

| Base | Observaciones | Algoritmo solicitado | Resultado principal |
|---|---:|---|---|
| `kmeans.csv`: publicaciones | 7.050 | K-means con y sin PCA | 3 grupos en ambos espacios |
| `dbscan.csv`: peso y altura | 500 | DBSCAN | 3 grupos y 31 puntos de ruido |
| `dbscan y kmeans.csv`: clientes | 200 | Ambos métodos | K-means: 4 grupos; DBSCAN: 8 grupos y 50 puntos de ruido |

Estos resultados son **descriptivos**, no predicciones ni clases verdaderas. Los números de grupo son etiquetas arbitrarias: el grupo 0 de un modelo no tiene por qué coincidir con el grupo 0 de otro.

## 2. Procedimiento

```mermaid
flowchart TD
    A[Tres bases CSV] --> B[Control de calidad<br/>se eliminan nulos, se conservan duplicados]
    B --> B2[Análisis de balanceo<br/>descriptivo, sin remuestreo]
    B2 --> C[Transformación cuando corresponde y estandarización]
    C --> D[K-means en variables originales]
    C --> E[PCA y K-means en componentes]
    C --> F[DBSCAN: búsqueda de N y epsilon]
    D --> G[Codo: k de 1 a 10]
    E --> G
    F --> H[Distancias a vecinos, silueta y ruido]
    G --> I[Perfiles de los grupos]
    H --> I
    I --> J[Comparación en la base de clientes]
```

### 2.1. Preparación y control de calidad

![Control de calidad](graficos/00_control_calidad.png)

Criterio aplicado: **se eliminan los nulos y se conservan los duplicados** ([resultados/control_calidad.csv](resultados/control_calidad.csv)).

| Base | Filas | Columnas totalmente vacías | Filas con nulos eliminadas | Duplicados exactos | Filas finales |
|---|---:|---|---:|---:|---:|
| Publicaciones | 7.050 | 4 (`Column1` a `Column4`): **eliminadas** | 0 | 51: **conservados** | 7.050 |
| Peso y altura | 500 | 0 | 0 | 0 | 500 |
| Clientes | 200 | 0 | 0 | 0 | 200 |

Las cuatro columnas vacías de publicaciones se eliminan como columnas: si se aplicara `dropna()` por filas con ellas presentes, se perderían las 7.050 filas. Después de quitarlas no queda ningún nulo, así que no se elimina ninguna fila. Los 51 duplicados se conservan porque no hay información para afirmar que sean errores de carga.

En publicaciones se usan ocho recuentos: comentarios, compartidos y los seis tipos de reacción. Se excluyen el identificador, la fecha y el tipo de publicación de la distancia; el tipo se utiliza después para describir los grupos. También se excluye `num_reactions` para evitar dar peso adicional al total junto con sus componentes: coincide con la suma de los seis tipos en 7.041 de 7.050 filas; en las otras 9 no coincide exactamente. Los duplicados se conservan porque no se dispone de información para decidir si son errores; pueden influir en los resultados.

Los recuentos de publicaciones son muy asimétricos, por lo que primero se aplica **log(1 + valor)** y luego estandarización. Para clientes se utilizan **edad, ingreso anual y puntaje de gasto**, estandarizados. `CustomerID` es un identificador y `Gender` se reserva para describir los grupos, sin introducirlo en la distancia. En peso y altura se estandarizan ambas variables.

La estandarización centra cada variable y la divide por su desvío estándar: evita que una unidad o escala numérica domine automáticamente la distancia. La base no proporciona una descripción formal de las unidades de peso y altura; por eso se informan con los nombres y valores originales, sin asumir unidades.

### 2.2. Balanceo: se analiza, pero no se remuestrea

![Balanceo](graficos/00_balanceo.png)

| Base | Variable | Distribución | Razón mayor/menor |
|---|---|---|---:|
| Publicaciones | `status_type` | photo 4.288 (60,8%), video 2.334 (33,1%), status 365 (5,2%), link 63 (0,9%) | **68,1 : 1** |
| Clientes | `Gender` | Female 112 (56%), Male 88 (44%) | 1,3 : 1 |
| Peso y altura | — | No tiene variable categórica | — |

Publicaciones está **fuertemente desbalanceada** por tipo; clientes está prácticamente equilibrada. Sin embargo, **no se aplicó sobremuestreo ni submuestreo**, a diferencia del parcial 1:

1. En el parcial 1 el balanceo se hizo porque había una **clase a predecir** y el modelo supervisado tendía a favorecer las clases frecuentes. En clustering **no hay clase objetivo**: `status_type` y `Gender` no entran en la distancia, solo se usan para describir los grupos.
2. **Sobremuestrear duplica puntos**, lo que mueve los centroides de K-means hacia las observaciones repetidas y, en DBSCAN, **crea densidad artificial**: un punto repetido N veces se vuelve núcleo por sí solo, y cambian los grupos y el ruido.
3. Submuestrear descartaría hasta el 98% de las fotos para igualar a los 63 links, perdiendo información real.

El desbalance sí se tiene en cuenta al interpretar: los porcentajes de tipo y género de los perfiles (secciones 3.3, 5 y 6) se comparan con estas proporciones globales. Por ejemplo, que el grupo 1 de publicaciones tenga 93,8% de videos es relevante porque en la base son solo el 33,1%.

### 2.3. K-means, codo y PCA

K-means asigna cada observación al centroide más próximo y actualiza los centroides para reducir la **inercia**, suma de distancias euclidianas al cuadrado dentro de los grupos. Se ensayan valores de **k entre 1 y 10**, con 20 inicializaciones y semilla 42.

Para hacer reproducible el método del codo, se normalizan los ejes de k y de inercia, y se elige el punto con mayor distancia a la recta que une los extremos de la curva. Es una **regla aproximada**, no demuestra que exista un único k óptimo; el gráfico permite juzgar si el codo es claro.

En PCA se retiene inicialmente la menor cantidad de componentes que explica al menos el **95% de la varianza**. Cuando esto no reduce la cantidad de variables, también se estudian dos componentes para poder analizar una reducción real. PCA se calcula sobre las variables ya estandarizadas y sin usar etiquetas.

La **silueta** mide cohesión y separación: valores cercanos a 1 indican grupos más separados; cercanos a 0 sugieren solapamiento. Para publicaciones se calcula con una muestra reproducible de 1.200 observaciones; en clientes se usan las 200. Cada silueta de K-means se calcula en el espacio donde se ajustó el modelo. **No se deben comparar directamente inercias de espacios con distinta dimensión**, ni interpretar una silueta mayor en PCA como prueba por sí sola de que el modelo original es peor.

### 2.4. DBSCAN y selección de parámetros

DBSCAN forma grupos a partir de regiones densas. Sus parámetros son:

- **N o `min_samples`:** mínimo de observaciones en el vecindario de un punto para que sea núcleo; en scikit-learn **incluye al propio punto**.
- **Épsilon o `eps`:** radio del vecindario, medido aquí como distancia euclidiana en variables estandarizadas. No está en unidades originales.
- La etiqueta **-1** indica ruido: observaciones que no se asignaron a ningún grupo con esos parámetros; no demuestra que sean errores.

Se ensayan `min_samples` = 4, 5, 8, 10 y 15. Para cada valor se calcula la distancia de cada punto a su vecino número N, contando el propio punto, y se prueban los cuantiles del 60% al 98% cada 2 puntos porcentuales, además del codo de esa curva ordenada. Se descartan soluciones con menos de dos grupos, silueta indefinida o **más del 30% de ruido**. Entre las restantes se elige la mayor silueta calculada **solo sobre los puntos no ruidosos**; ante empate se prefiere menos ruido, luego menor N y menor épsilon.

El límite de 30% es un criterio de trabajo explícito, no una regla universal. La silueta excluye el ruido y puede favorecer grupos pequeños o fragmentados. Por eso se informan también cobertura, tamaños y sensibilidad. Los parámetros seleccionados son **los mejores dentro de esta búsqueda y según este criterio**, no un óptimo universal.

---

## 3. Base de publicaciones: K-means con y sin PCA

### 3.1. Número de grupos

![Método del codo en publicaciones](graficos/publicaciones_codo.png)

| Espacio | Dimensiones | k por el codo | Inercia | Silueta |
|---|---:|---:|---:|---:|
| Variables transformadas y estandarizadas | 8 | **3** | 26.685,05 | 0,363 |
| Con PCA, al menos 95% de varianza | 6 | **3** | 24.654,80 | 0,401 |

La curva del codo y todos los valores ensayados están en [la tabla de búsqueda](resultados/publicaciones_kmeans_busqueda.csv).

### 3.2. PCA y comparación

![Varianza explicada de publicaciones](graficos/publicaciones_pca.png)

| Componente | PC1 | PC2 | PC3 | PC4 | PC5 | PC6 |
|---|---:|---:|---:|---:|---:|---:|
| Varianza individual | 56,64% | 11,68% | 8,61% | 8,29% | 6,96% | 4,21% |
| Varianza acumulada | 56,64% | 68,32% | 76,92% | 85,22% | 92,18% | **96,39%** |

Las cargas de PC1 son positivas en las ocho variables y son especialmente altas en comentarios, compartidos y reacciones `loves`: este eje resume, aproximadamente, un nivel general de interacción transformada. Las [cargas completas](resultados/publicaciones_pca_cargas.csv) permiten interpretar los demás ejes.

![Grupos de publicaciones](graficos/publicaciones_kmeans.png)

Los dos paneles muestran las etiquetas sobre **la misma proyección PC1–PC2**; los modelos se ajustaron en 8 y 6 dimensiones, respectivamente. Una superposición en el gráfico no implica que los puntos coincidan en todas las dimensiones. El **índice Rand ajustado (ARI) es 0,996** entre ambas asignaciones, por lo que la reducción conserva casi la misma partición. ARI es independiente de los números asignados a los grupos: 1 indica coincidencia completa.

### 3.3. Perfil de cada grupo sin PCA

Los promedios y medianas se presentan en la escala original, no en la transformada. El porcentaje de tipo se calcula dentro de cada grupo.

| Grupo | Cantidad | Comentarios: media / mediana | Compartidos: media / mediana | Likes: media / mediana | Videos | Interpretación |
|---|---:|---:|---:|---:|---:|---|
| 0 | 3.856 | 2,46 / 0 | 0,58 / 0 | 26,60 / 19 | 20,10% | Interacción baja; 74,97% son fotos |
| 1 | 1.015 | 1.439,73 / 828 | 254,90 / 194 | 323,96 / 177 | 93,79% | Mucha conversación y difusión; predominan videos |
| 2 | 2.179 | 50,89 / 13 | 9,73 / 1 | 497,78 / 228 | 27,86% | Más likes, con comentarios y compartidos inferiores al grupo 1; 61,54% son fotos |

En el grupo 2, los likes promedio superan los del grupo 1, por lo que no corresponde describir al grupo 1 como el máximo en todas las interacciones. Las diferencias entre media y mediana muestran la influencia de publicaciones con valores altos.

Con PCA, los grupos 1, 2 y 0 corresponden aproximadamente a los grupos 0, 1 y 2 originales, respectivamente. Sus tamaños son 3.850, 1.015 y 2.185; los perfiles detallados se encuentran en [perfiles sin PCA](resultados/publicaciones_kmeans_original_perfiles.csv) y [perfiles con PCA](resultados/publicaciones_kmeans_pca_perfiles.csv).

---

## 4. Base de peso y altura: DBSCAN

### 4.1. Búsqueda de N y épsilon

![Distancias a vecinos en peso y altura](graficos/peso_altura_distancias.png)

![Búsqueda de parámetros en peso y altura](graficos/peso_altura_dbscan_busqueda.png)

La búsqueda seleccionó **N = 15 y épsilon = 0,16448**, con **3 grupos**, **6,2% de ruido** y **silueta 0,7693** sobre las 469 observaciones asignadas. Otro candidato, N = 15 y épsilon = 0,16992, tiene la misma silueta y porcentaje de ruido; por el desempate se eligió el menor épsilon. La [tabla completa](resultados/peso_altura_dbscan_busqueda.csv) muestra las demás alternativas.

### 4.2. Grupos obtenidos

![DBSCAN aplicado a peso y altura](graficos/peso_altura_dbscan.png)

| Grupo | Cantidad | Weight medio | Height medio | Interpretación relativa |
|---|---:|---:|---:|---|
| 0 | 114 | 67,55 | 175,99 | Valores más altos de peso y altura |
| 1 | 235 | 61,95 | 169,61 | Valores intermedios |
| 2 | 120 | 53,63 | 162,78 | Valores más bajos |
| Ruido (-1) | 31 | 62,57 | 171,09 | Puntos dispersos o cercanos a los bordes, no necesariamente errores |

El grupo intermedio contiene más observaciones y presenta subestructuras visibles; DBSCAN las conecta según la densidad elegida. Los [perfiles completos](resultados/peso_altura_dbscan_perfiles.csv) incluyen medianas y las [etiquetas](resultados/peso_altura_dbscan_etiquetas.csv) permiten identificar cada observación.

---

## 5. Base de clientes: K-means y PCA

### 5.1. Codo y varianza

![Método del codo en clientes](graficos/clientes_codo.png)

![Varianza explicada en clientes](graficos/clientes_pca.png)

| Componente | PC1 | PC2 | PC3 |
|---|---:|---:|---:|
| Varianza individual | 44,27% | 33,31% | 22,43% |
| Varianza acumulada | 44,27% | **77,57%** | **100%** |

Para alcanzar el 95% deben mantenerse **los tres componentes**, por lo que no hay reducción efectiva. Es una rotación que conserva las distancias euclidianas: K-means produce la misma partición, con ARI = **1,000**. Para estudiar una reducción real se probó también **PCA con dos componentes**, que conserva 77,57% de la varianza y descarta 22,43%.

PC1 contrasta principalmente edad con puntaje de gasto; PC2 está dominada por ingreso. Los signos y valores precisos están en [cargas de PCA](resultados/clientes_pca_cargas.csv).

| Modelo | Dimensiones | k por el codo | Silueta en su espacio | ARI frente al modelo original |
|---|---:|---:|---:|---:|
| Sin PCA | 3 | 4 | 0,404 | 1,000 |
| PCA con criterio 95% | 3 | 4 | 0,404 | 1,000 |
| PCA reducido | 2 | 4 | 0,421 | 0,702 |

![K-means en clientes](graficos/clientes_kmeans.png)

El gráfico representa todos los modelos en el mismo plano PC1–PC2, aunque los dos primeros se ajustaron en tres dimensiones. La mayor silueta en dos dimensiones no prueba por sí sola una mejora: cambió el espacio y se perdió información.

### 5.2. Perfil de K-means sin reducción

Ingreso en miles de unidades monetarias según el nombre de la columna; puntaje en la escala 1–100 de la base. La tabla muestra **medias**:

| Grupo | Clientes | Edad media | Ingreso medio (k$) | Puntaje medio | Perfil |
|---|---:|---:|---:|---:|---|
| 0 | 65 | 53,98 | 47,71 | 39,97 | Clientes de mayor edad relativa, ingreso y gasto moderados |
| 1 | 40 | 32,88 | 86,10 | 81,53 | Ingreso alto y puntaje alto |
| 2 | 57 | 25,44 | 40,00 | 60,30 | Clientes más jóvenes, ingreso menor y gasto relativamente alto |
| 3 | 38 | 39,37 | 86,50 | 19,58 | Ingreso alto y puntaje bajo |

Los porcentajes de género y medianas figuran en [perfiles originales](resultados/clientes_kmeans_original_perfiles.csv). El PCA con tres componentes produce los mismos grupos.

### 5.3. Perfil con dos componentes

| Grupo | Clientes | Edad media | Ingreso medio (k$) | Puntaje medio |
|---|---:|---:|---:|---:|
| 0 | 69 | 52,14 | 46,33 | 40,07 |
| 1 | 58 | 30,00 | 79,09 | 70,78 |
| 2 | 38 | 25,61 | 32,63 | 67,50 |
| 3 | 35 | 41,69 | 88,23 | 17,29 |

La reducción altera parte de las asignaciones: por ejemplo, el grupo 1 reducido combina un perfil de ingreso y gasto altos con algunos clientes que el modelo original ubicaba en el grupo de jóvenes. Ver [perfiles de PCA reducido](resultados/clientes_kmeans_pca_2_perfiles.csv).

---

## 6. Base de clientes: DBSCAN

### 6.1. Selección de N y épsilon

![Distancias a vecinos en clientes](graficos/clientes_distancias.png)

![Búsqueda de parámetros en clientes](graficos/clientes_dbscan_busqueda.png)

Según el criterio de la sección 2.4 se seleccionaron **N = 4 y épsilon = 0,46465**: **8 grupos**, **50 observaciones de ruido (25%)** y **silueta 0,4784** entre los 150 clientes asignados. Por ejemplo, N = 4 y épsilon = 0,47146 produce 9 grupos, 21,5% de ruido y silueta 0,4568. Una pequeña variación cambia la partición; por lo tanto, la solución elegida debe interpretarse con cautela y no como una segmentación definitiva. La [búsqueda completa](resultados/clientes_dbscan_busqueda.csv) incluye soluciones no válidas para el criterio, a efectos de transparencia.

### 6.2. Perfil de cada grupo

![DBSCAN en clientes](graficos/clientes_dbscan.png)

El gráfico usa PC1–PC2 solo para visualizar; DBSCAN se ajustó en las tres variables estandarizadas.

| Grupo | Clientes | Edad media | Ingreso medio (k$) | Puntaje medio | Perfil relativo |
|---|---:|---:|---:|---:|---|
| 0 | 17 | 23,76 | 25,82 | 78,18 | Jóvenes, ingreso bajo y puntaje alto |
| 1 | 6 | 37,00 | 26,00 | 33,17 | Ingreso bajo y puntaje bajo a moderado |
| 2 | 4 | 53,50 | 28,50 | 11,75 | Mayor edad, ingreso y puntaje bajos |
| 3 | 52 | 53,46 | 54,48 | 48,15 | Mayor edad relativa, ingreso y puntaje medios |
| 4 | 27 | 24,07 | 53,67 | 51,07 | Jóvenes, ingreso y puntaje medios |
| 5 | 32 | 32,75 | 80,88 | 83,62 | Ingreso y puntaje altos |
| 6 | 8 | 42,88 | 79,75 | 14,00 | Ingreso alto y puntaje bajo |
| 7 | 4 | 20,75 | 76,25 | 8,00 | Jóvenes con ingreso alto y puntaje muy bajo |
| Ruido (-1) | 50 | 40,52 | 71,80 | 35,24 | Sin densidad suficiente para asignarse con estos parámetros |

Los grupos 1, 2 y 7 tienen solo 4–6 personas, por lo que sus promedios y porcentajes deben tratarse con especial cautela. El [archivo de perfiles](resultados/clientes_dbscan_perfiles.csv) incluye medianas y distribución de género.

---

## 7. Comparación de métodos en clientes

![Comparación de K-means y DBSCAN](graficos/clientes_comparacion.png)

| Aspecto | K-means original | DBSCAN |
|---|---|---|
| Criterio | Proximidad a 4 centroides | Densidad con N = 4 y eps = 0,46465 |
| Grupos | 4 | 8 |
| Observaciones asignadas | 200 de 200 | 150 de 200 |
| Ruido | No identifica ruido | 50 de 200: 25% |
| Silueta sobre todos los clientes | 0,404 | No aplicable bajo el criterio sin ruido |
| Silueta en los mismos 150 clientes no ruidosos | 0,4549 | 0,4784 |

Estas dos últimas siluetas se calcularon en el **mismo espacio original estandarizado** y sobre los **mismos 150 clientes**. Aun así, DBSCAN seleccionó sus parámetros maximizando su propia silueta, y descartó 50 observaciones; esta comparación no demuestra superioridad general.

El **ARI entre K-means original y DBSCAN es 0,681** sobre los 150 clientes no etiquetados como ruido. La coincidencia es considerable, pero no completa; ese ARI no describe los 50 clientes excluidos. Con K-means de dos componentes el ARI frente a DBSCAN es 0,642 sobre los mismos 150. La [tabla de correspondencia](resultados/clientes_comparacion_original.csv) muestra que:

- Los 32 clientes del grupo 5 de DBSCAN aparecen en el grupo 1 de K-means: perfil de ingreso y gasto altos.
- Los grupos 0 y 4 de DBSCAN, con 17 y 27 clientes respectivamente, están dentro del grupo 2 de K-means: DBSCAN distingue subgrupos de jóvenes.
- De los 38 clientes del grupo 3 de K-means, DBSCAN clasifica 23 como ruido y agrupa otros 12 en sus grupos 6 y 7: el perfil de ingreso alto y gasto bajo queda fragmentado.

**Conclusión:** K-means ofrece una segmentación más compacta y cubre todos los clientes; DBSCAN identifica zonas densas y separa ruido, pero aquí genera grupos pequeños y descarta una cuarta parte. Ninguno es intrínsecamente mejor: la elección depende del objetivo, de la tolerancia al ruido y de la utilidad de grupos pequeños.

## 8. Limitaciones y conclusiones generales

1. Los resultados dependen de las variables elegidas, la transformación, el escalado, el rango de búsqueda y el criterio de selección. El codo y la silueta son herramientas de apoyo, no pruebas de un número verdadero de grupos.
2. No hay etiquetas de referencia para validar los grupos. Las descripciones son asociaciones observadas, no relaciones causales.
3. En publicaciones el PCA de seis componentes conserva prácticamente la misma partición; los extremos y duplicados conservados pueden afectar los centroides.
4. En clientes, el criterio del 95% no reduce dimensiones. Con dos componentes sí hay reducción, pero se pierde 22,43% de varianza y cambian asignaciones.
5. DBSCAN distingue tres zonas de peso-altura con poco ruido. En clientes la solución es más sensible y fragmentada, con 25% de ruido; conviene revisar parámetros y utilidad de los grupos con conocimiento del dominio.

## 9. Reproducción

Desde esta carpeta, en PowerShell, con el entorno virtual existente en la raíz de `Projects`:

```powershell
& '..\..\..\.venv\Scripts\python.exe' '.\analisis_clustering.py'
```

El programa necesita `numpy`, `pandas`, `matplotlib` y `scikit-learn`; genera nuevamente los PNG y CSV, sobrescribiendo los archivos generados con los mismos nombres. Se ejecutó con Python 3.14.6, NumPy 2.5.3, pandas 3.0.6, Matplotlib 3.11.2 y scikit-learn 1.9.1. Con otras versiones pueden existir pequeñas diferencias numéricas o de etiquetas. Las tablas de perfiles y etiquetas están en [resultados/](resultados/).

## 10. Fuentes consultadas

- [W3Schools: K-means y método del codo](https://www.w3schools.com/python/python_ml_k-means.asp).
- [Towards Dev: guía de K-means en Python](https://towardsdev.com/k-means-clustering-algorithm-in-python-the-ultimate-guide-a9e53685cb46).
- [DataCamp: guía de DBSCAN](https://www.datacamp.com/tutorial/dbscan-clustering-algorithm).
- [AprendeIA: teoría de DBSCAN](https://aprendeia.com/2020/12/08/dbscan-teoria/).
- [Universidad Icesi: modelo DBSCAN](https://www.icesi.edu.co/editorial/intro-clustering-web/DBSCAN.html).
- [Bits and Bricks: aplicación espacial de DBSCAN](https://bitsandbricks.github.io/post/dbscan-machine-learning-para-detectar-centros-de-actividad-urbana/).
