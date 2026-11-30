# Parcial: clasificación de variedades de alubias secas (Dry Beans)

**Materia:** Inferencia Estadística  
**Base de datos:** `db/base de datos parcial.xlsx`, hoja `Dry_Beans_Dataset` (Koklu y Ozkan, 2020)  
**Código:** [analisis_alubias.py](analisis_alubias.py)  
**Gráficos:** carpeta [graficos/](graficos/)  
**Resultados numéricos:** carpeta [resultados/](resultados/)

---

## 1. Objetivo

La base contiene **13.611 granos de 7 variedades de alubias secas**. De la imagen de cada grano se calcularon 16 características:

- **12 de dimensión:** área, perímetro, largo de los ejes, etc.
- **4 de forma:** *ShapeFactor1* a *ShapeFactor4*.

El objetivo es **predecir la variedad de un grano a partir de esas 16 medidas**. Siguiendo la consigna, se corrieron todos los algoritmos vistos en la materia sobre dos versiones de los datos:

1. La **base original**, con las 16 variables.
2. La **base reducida con PCA**.

Después se compararon los resultados con matrices de confusión y métricas.

---

## 2. Paso a paso del procesamiento

```mermaid
flowchart TD
    A[Excel: 13.611 granos x 17 columnas] --> B[Control de calidad<br/>NA, valores inválidos, duplicados]
    B --> C[13.611 granos<br/>68 duplicados detectados y conservados]
    C --> D[Análisis de atípicos,<br/>balanceo y correlación]
    D --> E[División estratificada 70/30]
    E --> F[Entrenamiento: 9.527]
    E --> G[Prueba: 4.084<br/>no se modifica]
    F --> H[Estandarización]
    H --> I1[Base original<br/>16 variables]
    H --> I2[PCA<br/>4 componentes]
    I1 --> J[Balanceo por sobremuestreo<br/>2.482 por variedad]
    I2 --> J
    J --> K[7 algoritmos x 2 espacios<br/>= 14 modelos]
    K --> L[Matrices de confusión, accuracy,<br/>precision, recall, F1, validación cruzada]
    G --> L
    K --> M[Fronteras de decisión<br/>y SVM en PC1-PC2]
```

Registro generado por el script ([resultados/paso_a_paso.txt](resultados/paso_a_paso.txt)):

| Paso | Qué se hace | Resultado |
|---|---|---|
| 1 | Carga del Excel | 13.611 filas x 17 columnas (16 variables + clase) |
| 2 | Control de calidad | 0 faltantes, 0 valores inválidos, **68 duplicados detectados y conservados**: quedan **13.611** |
| 3 | Atípicos (regla IQR) | 3.017 filas con algún valor atípico. **No se eliminan** (ver 3.2) |
| 4 | Análisis de balanceo | **Desbalanceada**: DERMASON 3.546 frente a BOMBAY 522 (razón 6,8 a 1) |
| 5 | Correlación | **21 pares** de variables con correlación mayor a 0,9 en valor absoluto |
| 6 | División 70/30 estratificada | 9.527 granos para entrenar y 4.084 para probar |
| 7 | Estandarización | Media 0 y desvío 1, calculados solo con el entrenamiento |
| 8 | PCA | **4 componentes** explican el 95,1% de la varianza |
| 9 | Balanceo del entrenamiento | De 9.527 a 17.374 granos (2.482 por variedad) |
| 10 | Entrenamiento | 7 algoritmos x 2 espacios = 14 modelos |
| 11 | Métricas | Accuracy, accuracy balanceada, precision, recall, F1 y validación cruzada de 5 particiones |
| 12 | Barrido de PCA | Accuracy usando de 1 a 16 componentes |
| 13 | Efecto del balanceo | Mismos modelos entrenados con y sin balancear |
| 14 | Matrices de confusión | 14 matrices y descripción de los errores |
| 15 | Interpretación | Bayes (normales por variedad), LDA (ejes discriminantes) y PCA |
| 16 | Fronteras de decisión | Todos los algoritmos en el plano PC1-PC2 |
| 17 | SVM | Fronteras, vectores de soporte y margen del par más confundido |

> **Por qué importa el orden:** el balanceo, la estandarización y el PCA se calculan **solo con los datos de entrenamiento**, después de separar la prueba. Si se hicieran antes, el modelo vería información de los datos de prueba durante el entrenamiento y las métricas quedarían infladas (*data leakage*). En la validación cruzada se repite todo el proceso dentro de cada partición.

---

## 3. Manejo previo de la base

### 3.1 Valores faltantes (NA) y control de calidad

![Control de calidad](graficos/01_control_calidad.png)

Además de buscar celdas vacías, se verificó que los valores tuvieran sentido:

| Control | Resultado |
|---|---|
| Celdas vacías (NA) | 0 |
| Valores no numéricos en columnas numéricas | 0 |
| Clase vacía o mal escrita | 0 (se normalizaron mayúsculas y espacios) |
| Medidas menores o iguales a 0 (área, perímetro, ejes) | 0 |
| Proporciones fuera de [0, 1] (excentricidad, solidez, redondez, etc.) | 0 |
| Área convexa menor que el área (geométricamente imposible) | 0 |
| **Filas duplicadas** | **68** |

**Conclusión:** la base **no tiene valores faltantes ni inválidos**, así que no hubo que eliminar ni imputar datos. Sí se detectaron **68 filas exactamente repetidas** (0,5% de la base), que **se conservaron** como parte de la base original. Si una copia queda en entrenamiento y la otra en prueba, ese grano se evalúa con un dato ya visto. Con solo 68 filas, el efecto sobre las métricas es despreciable.

También se corrigieron dos nombres de columna: `AspectRation` pasó a `AspectRatio` y `roundness` a `Roundness`.

### 3.2 Valores atípicos

![Boxplots](graficos/03_boxplots_por_clase.png)

Según la regla del rango intercuartílico (IQR), 3.017 granos tienen al menos un valor atípico. **No se eliminaron**, porque en su mayoría no son errores de medición sino rasgos propios de cada variedad:

- **BOMBAY** es una variedad mucho más grande que el resto. Todos sus granos (522) resultan "atípicos" en área y área convexa. Eliminarlos haría desaparecer la variedad entera.
- **HOROZ** es alargada: 473 granos son atípicos en *AspectRatio*. Esa es justamente la característica que la identifica.
- **SEKER** es casi redonda: 828 granos son atípicos en excentricidad.

El detalle por variedad está en [resultados/atipicos_por_clase.csv](resultados/atipicos_por_clase.csv).

### 3.3 Balanceo de clases

![Distribución de clases](graficos/02_distribucion_clases.png)

La base **está desbalanceada**:

- DERMASON representa el 26% de los granos.
- BOMBAY apenas el 3,8%.
- La variedad más frecuente tiene **6,8 veces** más granos que la menos frecuente.

Un modelo entrenado así tiende a favorecer a las variedades frecuentes.

**Solución aplicada:** **sobremuestreo aleatorio** del conjunto de entrenamiento. Se repiten al azar granos de las variedades minoritarias hasta que todas tienen 2.482 granos. **El conjunto de prueba no se toca**, para evaluar sobre la proporción real.

![Balanceo](graficos/08_balanceo.png)

Como el desbalance afecta a la *accuracy* común, también se informan la **accuracy balanceada** (el promedio del *recall* de cada variedad) y el **F1 macro** (el promedio del F1 de las 7 variedades, todas con el mismo peso).

### 3.4 Correlación entre variables

![Correlación](graficos/04_correlacion.png)

Como anticipó el enunciado, muchas variables son **redundantes**: hay 21 pares con correlación mayor a 0,9 en valor absoluto. Algunos ejemplos:

| Variables | r | Por qué ocurre |
|---|---|---|
| Area – ConvexArea | 1,000 | En granos convexos, ambas áreas son prácticamente iguales |
| Compactness – ShapeFactor3 | 0,999 | ShapeFactor3 es, por definición, Compactness al cuadrado |
| Perimeter – EquivDiameter | 0,991 | Ambas miden el "tamaño" del grano |
| AspectRatio – Compactness | -0,988 | Un grano más alargado es menos compacto |

Esta redundancia tiene dos consecuencias:

1. **Justifica el PCA:** muchas variables "dicen lo mismo" y se pueden resumir en pocos componentes.
2. **Afecta a QDA:** sin ajustes, el algoritmo **no pudo entrenarse**. Las matrices de covarianza de cada variedad resultan casi singulares, es decir, no se pueden invertir (`LinAlgError: covariance matrix is not full rank`). Se resolvió con una pequeña regularización (`reg_param = 0.01`), que suma un valor chico a la diagonal de cada matriz de covarianza para que se pueda invertir.

---

## 4. Análisis de Componentes Principales (PCA)

### 4.1 Varianza explicada

![Varianza PCA](graficos/05_pca_varianza.png)

| Componente | PC1 | PC2 | PC3 | PC4 | PC5 | PC6 |
|---|---|---|---|---|---|---|
| Varianza explicada | 55,5% | 26,4% | 8,1% | 5,1% | 2,7% | 1,1% |
| Acumulada | 55,5% | 81,9% | 90,0% | **95,1%** | 97,8% | 98,9% |

Con el criterio habitual de conservar el **95% de la varianza**, quedan **4 componentes**. Es decir, **16 variables correlacionadas se resumen en 4 componentes no correlacionados**.

### 4.2 Interpretación de los componentes

![Cargas PCA](graficos/06_pca_cargas.png)

- **PC1 (55,5%) - "Tamaño":** cargas positivas en área, perímetro, ejes y diámetro; negativas en los *ShapeFactor* y la redondez. Separa los granos grandes (BOMBAY, CALI, BARBUNYA) de los chicos (DERMASON, SEKER).
- **PC2 (26,4%) - "Alargamiento":** positivo en eje menor, compacidad y redondez; negativo en *AspectRatio* y excentricidad. Separa a **HOROZ** (alargada) de **SEKER** (redonda).
- **PC3 (8,1%) - "Solidez":** dominada por *Solidity* y *ShapeFactor4*, que indican qué tan regular es el contorno del grano.
- **PC4 (5,1%) - "Extensión":** dominada casi solo por *Extent* (carga 0,95), la proporción del rectángulo que ocupa el grano.

![Biplot](graficos/07_pca_biplot.png)

En el biplot, las flechas de *Area* y *ConvexArea*, y las de *Compactness* y *ShapeFactor3*, quedan **superpuestas**: son variables redundantes. BOMBAY aparece completamente aislada. DERMASON y SIRA, en cambio, quedan superpuestas en el plano: anticipa dónde estarán los errores.

![Proyección PCA](graficos/16_pca_proyeccion.png)

---

## 5. Algoritmos utilizados

| Algoritmo | Idea principal | Tipo de frontera | Supuestos |
|---|---|---|---|
| **Bayes ingenuo gaussiano** | Teorema de Bayes: elige la variedad más probable dadas las medidas | Curva | Variables **independientes** y normales dentro de cada variedad |
| **LDA** (Análisis Discriminante Lineal) | Bayes con normales que comparten la matriz de covarianza | **Recta** | Normalidad y misma covarianza en todas las variedades |
| **QDA** (Análisis Discriminante Cuadrático) | Igual que LDA, pero con una covarianza propia por variedad | **Cuadrática** | Normalidad. Necesita invertir covarianzas (por eso se regularizó) |
| **Regresión logística** (complementario) | Modela directamente la probabilidad de cada variedad | Recta | No supone normalidad |
| **KNN, k = 5** (complementario) | Asigna la variedad más común entre los 5 granos más parecidos | Irregular | Ninguno. Sensible a la escala (por eso se estandarizó) |
| **SVM lineal** | Busca el hiperplano con **máximo margen** entre las clases | Recta | Ninguno sobre la distribución |
| **SVM RBF** | SVM con un *kernel* gaussiano | Curva y flexible | Ninguno sobre la distribución |

La fórmula que aplica Bayes ingenuo es:

$$P(\text{variedad} \mid x_1,\dots,x_{16}) \propto P(\text{variedad}) \prod_{i=1}^{16} P(x_i \mid \text{variedad})$$

Puede multiplicar las 16 probabilidades por separado **solo si las variables son independientes**. En esta base no lo son: ya se vio que hay 21 pares con $|r| > 0{,}9$.

![Bayes densidades](graficos/14_bayes_densidades.png)

En el gráfico se ve cómo "imagina" Bayes cada variable: una campana por variedad. BOMBAY queda siempre aislada. DERMASON y SIRA, en cambio, tienen campanas casi superpuestas en todas las variables.

![LDA](graficos/15_lda_proyeccion.png)

LDA busca los ejes que **mejor separan** las variedades. PCA, en cambio, busca los de **mayor varianza**, sin mirar las etiquetas. Con 2 ejes, LDA concentra el 82,7% de la separación entre variedades.

---

## 6. Resultados

### 6.1 Métricas en el conjunto de prueba (4.084 granos)

| Espacio | Modelo | Accuracy | Accuracy balanceada | Precision macro | Recall macro | F1 macro | CV accuracy (5 folds) |
|---|---|---|---|---|---|---|---|
| Original | Bayes ingenuo | 89,6% | 90,8% | 90,9% | 90,8% | 90,7% | 89,5% ± 0,8 |
| Original | LDA | 89,8% | 91,8% | 92,6% | 91,8% | 91,8% | 89,8% ± 0,7 |
| Original | QDA | 91,3% | 93,0% | 92,9% | 93,0% | 92,9% | 91,9% ± 0,7 |
| Original | Regresión logística | 91,7% | 93,3% | 93,1% | 93,3% | 93,2% | 92,0% ± 0,8 |
| Original | KNN (k=5) | 90,8% | 92,3% | 92,0% | 92,3% | 92,2% | 91,4% ± 0,5 |
| Original | SVM lineal | 92,1% | 93,4% | 93,3% | 93,4% | 93,4% | 92,4% ± 0,6 |
| Original | **SVM RBF** | **92,4%** | **93,7%** | **93,7%** | **93,7%** | **93,7%** | **92,7% ± 0,6** |
| PCA (4) | Bayes ingenuo | 86,5% | 87,4% | 87,5% | 87,4% | 87,3% | 86,4% ± 0,6 |
| PCA (4) | LDA | 87,7% | 88,5% | 88,7% | 88,5% | 88,4% | 87,3% ± 0,9 |
| PCA (4) | QDA | 88,4% | 89,1% | 89,0% | 89,1% | 89,0% | 88,4% ± 0,8 |
| PCA (4) | Regresión logística | 88,5% | 89,1% | 89,0% | 89,1% | 89,0% | 88,5% ± 0,7 |
| PCA (4) | KNN (k=5) | 86,5% | 86,9% | 86,4% | 86,9% | 86,6% | 86,1% ± 0,7 |
| PCA (4) | SVM lineal | 88,6% | 89,1% | 89,0% | 89,1% | 89,0% | 88,8% ± 0,7 |
| PCA (4) | SVM RBF | 89,3% | 89,8% | 89,9% | 89,8% | 89,8% | 89,2% ± 0,7 |

Tabla completa: [resultados/metricas.csv](resultados/metricas.csv).

![Comparación de métricas](graficos/09_comparacion_metricas.png)

![Validación cruzada](graficos/10_validacion_cruzada.png)

**Lectura de la tabla:**

- **El mejor modelo es SVM con kernel RBF sobre la base original:** 92,4% de accuracy y 93,7% de F1 macro.
- La validación cruzada confirma el orden (92,7% ± 0,6), así que el resultado no depende de una división al azar en particular.
- **El ranking de algoritmos es casi el mismo en los dos espacios:** SVM RBF > SVM lineal > regresión logística ≈ QDA > LDA > Bayes ingenuo. La excepción es **KNN**: en la base original queda en el medio de la tabla, pero con PCA cae al último lugar.
- **Con las 4 componentes del PCA, todos los algoritmos pierden entre 2 y 4 puntos de accuracy.**

### 6.2 ¿Cuántas componentes hacen falta? Base original frente a PCA

![Accuracy vs componentes](graficos/10b_accuracy_vs_componentes.png)

Este gráfico explica la diferencia anterior:

- Con **1 componente** la accuracy es ≈61%. Con **2**, salta a ≈86%.
- Con **4 componentes (95% de la varianza)** se llega a ≈87-89%.
- Con **5 componentes (97,8% de la varianza)**, todos los algoritmos salvo Bayes ingenuo **quedan a menos de medio punto de la base original**. Por ejemplo, SVM RBF obtiene 92,3% con 5 componentes y 92,4% con las 16 variables.
- A partir de 5 componentes, agregar más no mejora el resultado.

**Conclusión sobre el PCA:** la base tiene en realidad **unas 5 dimensiones de información útil**, no 16. **PCA permite descartar 11 de las 16 variables sin perder capacidad predictiva.** En cambio, el criterio estándar del 95% (4 componentes) resulta un poco corto: PC5 explica solo el 2,7% de la varianza, pero esa información sirve para separar variedades parecidas.

**Bayes ingenuo es un caso especial:**

- Su mejor resultado con PCA (89,2% con 5 componentes) no supera a la base original (89,6%).
- Con las 16 componentes baja a 87,2%. Los últimos componentes casi no tienen varianza: son "ruido", y Bayes ingenuo les da el mismo peso que a los demás al multiplicar las 16 probabilidades.

### 6.3 Efecto del balanceo

![Efecto del balanceo](graficos/11_efecto_balanceo.png)

| Modelo | Accuracy sin balancear | Accuracy balanceando | Acc. balanceada sin balancear | Acc. balanceada balanceando |
|---|---|---|---|---|
| Bayes ingenuo | 89,7% | 89,6% | 90,8% | 90,8% |
| LDA | 90,4% | 89,8% | 91,7% | **91,8%** |
| QDA | 91,7% | 91,3% | 93,1% | 93,0% |
| Regresión logística | 92,2% | 91,7% | 93,4% | 93,3% |
| KNN (k=5) | 91,8% | 90,8% | 92,9% | 92,3% |
| SVM lineal | 92,4% | 92,1% | 93,5% | 93,4% |
| SVM RBF | 92,5% | 92,4% | 93,6% | **93,7%** |

**Análisis:**

- **Variedades minoritarias:** al balancear, mejora el *recall* de BARBUNYA (hasta +2,8 puntos) y de SIRA (hasta +2,0). Es decir, se detectan mejor.
- **Variedad mayoritaria:** baja el *recall* de DERMASON (hasta -5,1 puntos en LDA). El modelo deja de "preferirla" por ser la más frecuente.
- **Resultado global:** como DERMASON es la variedad más numerosa en la prueba, la accuracy total baja levemente en todos los modelos (entre 0,1 y 1 punto). La **accuracy balanceada**, que trata a todas las variedades por igual, se mantiene prácticamente igual: sube en LDA y SVM RBF y baja algo en KNN.
- **Por qué el efecto es moderado:** la variedad minoritaria, BOMBAY, es la **más fácil de reconocer**, con un *recall* de 99-100% con o sin balanceo. El desbalance perjudica sobre todo cuando la clase minoritaria se parece a otra, como pasa con BARBUNYA y CALI.

**Decisión:** se mantiene el balanceo. Proporciona un clasificador más **equitativo entre variedades**: en el mejor modelo (SVM RBF), el *recall* de la variedad peor reconocida sube de 88,0% a 88,9%, a cambio de perder 0,1 puntos de accuracy total. Además, la consigna valora el tratamiento del desbalance.

### 6.4 Matrices de confusión

En todas las matrices, las **filas** son la variedad real y las **columnas** la predicha. La diagonal muestra los aciertos y lo que queda fuera de ella son los errores.

**Base original (16 variables):**

![Matrices originales](graficos/12_matrices_confusion_original.png)

**Base PCA (4 componentes):**

![Matrices PCA](graficos/12_matrices_confusion_pca.png)

**Mejor modelo, normalizada por fila** (cada fila suma 100%; la diagonal es el *recall* de cada variedad):

![Mejor matriz](graficos/13_matriz_confusion_mejor_normalizada.png)

#### Detalle de los errores de cada algoritmo

El detalle completo, con precision, recall y F1 por variedad para los 14 modelos, está en [resultados/errores_matriz_confusion.txt](resultados/errores_matriz_confusion.txt).

| Espacio | Modelo | Errores (de 4.084) | Variedades con menor recall | Principales confusiones |
|---|---|---|---|---|
| Original | Bayes ingenuo | 423 | BARBUNYA 79,3%, DERMASON 85,4% | 120 DERMASON → SIRA; 59 BARBUNYA → CALI |
| Original | LDA | 416 | DERMASON 79,1%, BARBUNYA 85,4% | 194 DERMASON → SIRA (18,2% de los DERMASON); 41 SEKER → SIRA |
| Original | QDA | 354 | DERMASON 85,9%, SIRA 89,6% | 121 DERMASON → SIRA; 47 SIRA → DERMASON |
| Original | Regresión logística | 338 | DERMASON 87,1%, SIRA 88,7% | 114 DERMASON → SIRA; 50 SIRA → DERMASON |
| Original | KNN (k=5) | 376 | SIRA 85,5%, DERMASON 88,3% | 93 DERMASON → SIRA; 67 SIRA → DERMASON |
| Original | SVM lineal | 324 | SIRA 88,2%, DERMASON 89,1% | 95 DERMASON → SIRA; 59 SIRA → DERMASON |
| Original | **SVM RBF** | **310** | DERMASON 88,9%, SIRA 89,9% | 95 DERMASON → SIRA; 52 SIRA → DERMASON |
| PCA (4) | Bayes ingenuo | 551 | **BARBUNYA 68,8%**, DERMASON 83,4% | 132 DERMASON → SIRA; 83 BARBUNYA → CALI |
| PCA (4) | LDA | 501 | BARBUNYA 71,3%, DERMASON 84,1% | 132 DERMASON → SIRA; 83 BARBUNYA → CALI |
| PCA (4) | QDA | 474 | BARBUNYA 72,8%, DERMASON 86,4% | 112 DERMASON → SIRA; 84 BARBUNYA → CALI |
| PCA (4) | Regresión logística | 471 | BARBUNYA 74,3%, CALI 85,1% | 109 DERMASON → SIRA; 76 BARBUNYA → CALI |
| PCA (4) | KNN (k=5) | 551 | BARBUNYA 73,0%, CALI 73,8% | 113 CALI → BARBUNYA; 87 BARBUNYA → CALI |
| PCA (4) | SVM lineal | 465 | BARBUNYA 73,3%, CALI 85,7% | 92 DERMASON → SIRA; 81 BARBUNYA → CALI |
| PCA (4) | SVM RBF | 438 | BARBUNYA 73,6%, CALI 87,3% | 97 DERMASON → SIRA; 82 BARBUNYA → CALI |

**Análisis de los errores:**

1. **BOMBAY prácticamente nunca se confunde:** su *recall* es del 100% en 11 de los 14 modelos, y en los otros 3 hay un solo grano mal clasificado (99,4%). Es una variedad mucho más grande que el resto y queda aislada en todos los gráficos.
2. **DERMASON ↔ SIRA es la confusión principal** en todos los algoritmos. Son las dos variedades más chicas y con formas parecidas, y en el plano PCA se superponen. Incluso el mejor modelo clasifica el 8,9% de los DERMASON como SIRA y el 6,6% de los SIRA como DERMASON.
3. **BARBUNYA ↔ CALI es la segunda confusión.** Ambas son grandes y de forma similar. **Con PCA (4 componentes) esta confusión empeora mucho:** el *recall* de BARBUNYA cae de alrededor del 90% a 69-74%. La información que las separa está en la quinta componente, que el criterio del 95% descarta (ver sección 6.2).
4. **LDA tiene el peor *recall* de DERMASON (79,1%).** Al suponer la misma covarianza para todas las variedades, traza fronteras rectas que no se adaptan a la forma real de los grupos. QDA y SVM RBF, con fronteras curvas, reducen esa confusión.
5. **Los errores son coherentes con la morfología:** casi no hay confusiones entre variedades de tamaño o forma muy distintos (por ejemplo, SEKER y HOROZ). Los errores se concentran entre variedades parecidas, que serían difíciles de distinguir incluso a simple vista.

---

## 7. Fronteras de decisión

Para poder dibujar las fronteras en un plano, cada algoritmo se reentrenó **usando solo PC1 y PC2** (81,9% de la varianza). El color de fondo indica qué variedad predice el modelo en cada zona, y los puntos son 1.500 granos de prueba.

![Fronteras de decisión](graficos/17_fronteras_decision.png)

| Algoritmo | Forma de la frontera | Accuracy (solo PC1-PC2) |
|---|---|---|
| Bayes ingenuo | Curvas (elipses alineadas con los ejes) | 85,4% |
| LDA | **Rectas** | 86,1% |
| QDA | **Parábolas o elipses** | **86,6%** |
| Regresión logística | Rectas | 86,1% |
| KNN (k=5) | **Irregulares**, con "islas" en las zonas mezcladas | 82,4% |
| SVM lineal | Rectas | 86,3% |
| SVM RBF | **Curvas flexibles** | **86,6%** |

**Observaciones:**

- **BOMBAY, SEKER y HOROZ** ocupan regiones bien definidas en todos los modelos.
- **DERMASON y SIRA** comparten una franja angosta. Ningún tipo de frontera logra separarlas por completo con solo 2 componentes.
- **KNN** genera fronteras muy irregulares en la zona BARBUNYA-CALI. Se adapta al "ruido" de los datos de entrenamiento (sobreajuste), y por eso es el peor modelo en 2D.
- **SVM RBF y QDA** generan una zona de BARBUNYA "aislada" entre CALI y BOMBAY, en una región casi sin granos. Es un efecto de la flexibilidad de las fronteras curvas. No afecta la accuracy, pero muestra que la frontera puede ser arbitraria donde no hay datos.
- **Con solo 2 componentes, todos los modelos bajan a 82-87%**, frente al 89-92% con más información. Confirma que las componentes 3 a 5 aportan información para clasificar.

---

## 8. Máquina de soporte vectorial (SVM)

### 8.1 Idea del algoritmo

SVM busca la frontera que deja el **mayor margen posible** entre las clases. Los granos ubicados sobre el borde del margen, o del lado equivocado, se llaman **vectores de soporte**: son los únicos que definen la frontera. El parámetro $C = 1$ define un **margen suave**: se permiten algunos errores a cambio de una frontera más general.

Con 7 variedades, SVM entrena **un clasificador por cada par** (21 clasificadores, enfoque "uno contra uno") y asigna a cada grano la variedad que gana más comparaciones.

### 8.2 SVM multiclase en el plano PC1-PC2

![SVM multiclase](graficos/18_svm_multiclase.png)

Los círculos negros marcan los vectores de soporte. Se concentran en las zonas de frontera, sobre todo entre DERMASON y SIRA y entre BARBUNYA y CALI. En las regiones "puras", como el centro de BOMBAY o de SEKER, casi no hay vectores de soporte.

### 8.3 Vectores de soporte por variedad (modelo con las 16 variables)

![Vectores de soporte](graficos/19_svm_vectores_soporte.png)

| Variedad | SVM lineal | SVM RBF |
|---|---|---|
| BARBUNYA | 358 | 436 |
| **BOMBAY** | **5** | **25** |
| CALI | 426 | 507 |
| DERMASON | 535 | 602 |
| HOROZ | 318 | 358 |
| SEKER | 267 | 300 |
| **SIRA** | **831** | **877** |
| **Total** | 2.740 (15,8% del entrenamiento) | 3.105 (17,9%) |

La cantidad de vectores de soporte **mide la dificultad de cada variedad**:

- **BOMBAY necesita solo 5** con el kernel lineal: está tan separada que pocos puntos alcanzan para definir su frontera.
- **SIRA necesita 831**: está en el medio de DERMASON, SEKER y HOROZ, y limita con las tres.

### 8.4 Hiperplano y margen: DERMASON frente a SIRA

Para ver el concepto de margen se entrenó una SVM lineal **solo con el par más confundido**, DERMASON y SIRA. Se usaron las 2 componentes principales de ese par y se dibujó una muestra de 250 granos de cada variedad.

![SVM margen](graficos/20_svm_margen_binario.png)

- **Línea llena:** el hiperplano, es decir, la frontera de decisión.
- **Líneas punteadas:** los bordes del margen.
- **Puntos con círculo:** los vectores de soporte. En total son 1.009 de 4.327 granos (23%).

Que casi una cuarta parte de los granos sean vectores de soporte confirma que **las dos variedades se superponen**: muchos granos caen dentro del margen o del lado equivocado. Ningún hiperplano puede separarlas por completo con estas medidas.

---

## 9. Conclusiones

1. **Calidad de la base:** no hay valores faltantes ni inválidos. Se detectaron **68 filas duplicadas** (0,5%), que se conservaron. Los valores atípicos también se conservaron porque representan rasgos reales de las variedades (BOMBAY grande, HOROZ alargada).
2. **Desbalance:** la base **está desbalanceada** (razón 6,8 a 1). El sobremuestreo del entrenamiento hizo los modelos más equitativos entre variedades: subió el *recall* de BARBUNYA y SIRA, a cambio de bajar algo el de DERMASON. El efecto es moderado porque la variedad minoritaria (BOMBAY) es la más fácil de reconocer.
3. **Correlación y PCA:** hay mucha redundancia, con 21 pares de variables con $|r| > 0{,}9$. **Con 5 componentes principales (97,8% de la varianza) se obtiene la misma accuracy que con las 16 variables.** El criterio del 95% (4 componentes) pierde entre 2 y 4 puntos, sobre todo al separar BARBUNYA de CALI.
4. **Mejor algoritmo:** **SVM con kernel RBF sobre la base original.** Obtiene 92,4% de accuracy, 93,7% de F1 macro y 92,7% ± 0,6 en validación cruzada. Le siguen SVM lineal (92,4% en CV) y regresión logística (92,0%).
5. **Algoritmos más débiles:** **Bayes ingenuo** (89,5% en CV) y **LDA** (89,8% en CV). Sus supuestos no se cumplen: Bayes supone independencia entre variables muy correlacionadas, y LDA supone la misma covarianza para todas las variedades. **QDA** mejora a LDA (91,9%), pero necesitó regularización por la redundancia entre variables.
6. **Errores:** se concentran en dos pares de variedades parecidas, **DERMASON ↔ SIRA** y **BARBUNYA ↔ CALI**. **BOMBAY se clasifica prácticamente sin errores** (como máximo 1 grano por modelo).
7. **Recomendación:** para clasificar granos nuevos, usar **SVM RBF**. Si se busca un modelo más simple y rápido, se puede aplicar **PCA con 5 componentes y después SVM RBF o regresión logística**, sin pérdida de precisión.

---

## 10. Cómo reproducir los resultados

Desde la carpeta `parcial/`, con el entorno virtual activado:

```bash
pip install numpy pandas matplotlib scikit-learn openpyxl
python analisis_alubias.py
```

El proceso tarda unos 2 minutos. Regenera todos los gráficos en `graficos/` y los siguientes archivos en `resultados/`:

| Archivo | Contenido |
|---|---|
| `paso_a_paso.txt` | Registro de cada etapa del procesamiento |
| `control_calidad.csv` | Controles de NA, valores inválidos y duplicados |
| `atipicos_por_clase.csv` | Cantidad de valores atípicos por variable y variedad |
| `correlaciones_altas.csv` | Pares de variables con $|r| > 0{,}9$ |
| `pca_cargas.csv` | Cargas de cada variable en los componentes principales |
| `metricas.csv` | Todas las métricas de los 14 modelos |
| `accuracy_vs_componentes.csv` | Accuracy según la cantidad de componentes |
| `efecto_balanceo.csv` | Comparación con y sin balanceo |
| `errores_matriz_confusion.txt` | Descripción de errores y métricas por variedad |
| `accuracy_fronteras_2d.csv` | Accuracy de los modelos entrenados solo con PC1-PC2 |

El script también se puede ejecutar celda por celda en VS Code, porque está dividido con marcadores `# %%`.
