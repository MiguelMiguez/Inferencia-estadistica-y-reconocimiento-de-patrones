# PCA aplicado a la base de vinos

## 1. Objetivo

Este documento explica qué hace el algoritmo de PCA (Principal Component Analysis) y cómo se aplica a la base de datos `Wine.csv` del proyecto. La base contiene mediciones químicas de vinos y una columna `Class` que indica la clase del vino (1, 2 o 3).

La idea principal es reducir la cantidad de variables originales a un número menor de componentes principales, manteniendo la mayor parte de la información posible y permitiendo visualizar mejor los datos.

---

## 2. Estructura de la base de datos

La base tiene 13 variables descriptivas y 1 variable objetivo (`Class`):

- Alcohol
- Malic acid
- Ash
- Alcalinity of ash
- Magnesium
- Total phenols
- Flavanoids
- Nonflavanoid phenols
- Proanthocyanins
- Color intensity
- Hue
- OD280/OD315 of diluted wines
- Proline

La distribución de clases en la base es:

- Clase 1: 59 vinos
- Clase 2: 71 vinos
- Clase 3: 48 vinos

---

## 3. ¿Qué es PCA?

PCA es un método de reducción de dimensionalidad no supervisado.

Su objetivo es encontrar nuevas variables llamadas componentes principales, que son combinaciones lineales de las variables originales.

Por ejemplo, si las variables originales son:

$$
X_1, X_2, X_3, \dots, X_n
$$

entonces un componente principal puede expresarse como:

$$
PC_1 = a_1 X_1 + a_2 X_2 + \dots + a_n X_n
$$

y otro componente principal como:

$$
PC_2 = b_1 X_1 + b_2 X_2 + \dots + b_n X_n
$$

Los coeficientes `a_i` y `b_i` se eligen para que:

- el primer componente capture la mayor varianza posible,
- el segundo capture la mayor varianza restante, sin estar correlacionado con el primero,
- y así sucesivamente.

Esto permite resumir la información de muchas variables en pocas dimensiones, normalmente 2 o 3 para graficar.

---

## 4. ¿Por qué es útil aquí?

En esta base hay muchas variables químicas relacionadas entre sí. Por ejemplo:

- Flavanoids y Total phenols suelen moverse juntos.
- Alcohol y Proline pueden estar asociados con el perfil del vino.
- El conjunto completo de variables tiene mucha redundancia.

PCA ayuda a encontrar la estructura interna del dataset sin perder demasiada información. También permite ver si las clases de vinos se separan visualmente en un espacio más simple.

---

## 5. Cómo se aplica en este caso

El código realiza estos pasos:

1. Lee la base `Wine.csv`
2. Selecciona las variables numéricas
3. Aplica PCA sobre esas variables
4. Obtiene dos componentes principales (PC1 y PC2)
5. Grafica cada punto según su proyección en esos dos ejes
6. Colorea cada punto según la clase del vino

El resultado es una proyección 2D donde cada vino queda representado por dos coordenadas nuevas, en vez de las 13 variables originales.

---

## 6. Gráficos generados

### 6.1. Datos originales: Alcohol vs intensidad de color

![Datos originales](pca_01_datos_originales.png)

Este gráfico muestra la relación directa entre dos variables originales: Alcohol y Color intensity. Se pueden observar diferencias entre clases, pero la información sigue dispersa porque la base tiene muchas más dimensiones.

### 6.2. PCA: visualización en 2 componentes principales

![PCA en 2 dimensiones](pca_02_componentes_principales.png)

Este es el gráfico principal del análisis. Cada punto representa un vino, pero ahora está en un espacio de 2 dimensiones construido por PCA. En lugar de 13 variables, cada vino queda definido por dos componentes.

### 6.3. Varianza explicada por cada componente

![Varianza explicada](pca_03_varianza_explicada.png)

La métrica clave es la varianza explicada:

- PC1: 0.99809123
- PC2: 0.00173592

La suma es:

$$
0.99809123 + 0.00173592 = 0.9998271461
$$

Eso significa que, para esta base, los dos primeros componentes explican aproximadamente el 99.98% de la variabilidad total.

Esto indica que casi toda la información de las 13 variables puede resumirse en esos dos ejes.

### 6.4. PCA con escalar (StandardScaler)

![PCA con escalado](pca_04_pca_escalado.png)

Aquí se hace el mismo análisis pero normalizando las variables con `StandardScaler`, que convierte todas las variables a una escala comparable antes del PCA.

Esto es importante porque algunas variables tienen escalas muy distintas, como `Proline` (valores de alrededor de 1000) y otras variables con valores cercanos a 1 o 2. Si no se escalan, PCA puede darle mucha más importancia a variables con mayor magnitud aunque no sean necesariamente las más relevantes.

---

## 7. Resultado real obtenido con la base

Los valores reales calculados con la base de vinos fueron:

- Varianza explicada por PC1: 0.99809123
- Varianza explicada por PC2: 0.00173592
- Total explicada por PC1 + PC2: 0.9998271461

Esto demuestra que el PCA hace una reducción muy efectiva: dos dimensiones bastan para representar casi toda la estructura del dataset.

Además, el primer componente principal está fuertemente influido por dos variables muy grandes dentro del conjunto:

- `Magnesium` ≈ 0.0179
- `Proline` ≈ 0.9998

Eso indica que `Proline` tiene una carga muy alta en el primer componente, por lo que es una variable muy importante para diferenciar vinos en este eje principal.

---

## 8. Interpretación práctica

PCA no clasifica vinos por sí mismo. Lo que hace es:

- transformar las características originales a un sistema de coordenadas nuevo,
- encontrar las direcciones donde los datos se distinguen más,
- y permitir observar patrones de agrupamiento.

Si las clases 1, 2 y 3 aparecen separadas en el gráfico del PCA, entonces el conjunto de variables tiene información útil para distinguir las clases. Si aparecen mezcladas, entonces esas variables no logran separar bien los grupos.

En este caso, como la base es bastante estructurada, el PCA permite visualizar muy bien la organización de los vinos en un espacio 2D.

---

## 9. Conclusión

PCA aplicado a esta base de vinos se usa para:

- reducir 13 variables a 2 componentes principales,
- conservar casi toda la información,
- visualizar mejor la separación entre vinos,
- detectar qué características más influyen en la variación del dataset.

Es una herramienta muy útil en análisis exploratorio de datos, especialmente cuando hay muchas variables y se quiere comprender la estructura interna de la información.

---

## 10. Archivos generados

- [pca_vinos_explicacion.py](pca_vinos_explicacion.py)
- [pca_01_datos_originales.png](pca_01_datos_originales.png)
- [pca_02_componentes_principales.png](pca_02_componentes_principales.png)
- [pca_03_varianza_explicada.png](pca_03_varianza_explicada.png)
- [pca_04_pca_escalado.png](pca_04_pca_escalado.png)

Estos archivos están en la misma carpeta del proyecto y se pueden abrir directamente para revisar el análisis completo.
