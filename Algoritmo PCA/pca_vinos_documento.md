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

## 7.1. Tabla de cargas por variable y componente principal

La siguiente tabla muestra la contribución de cada variable en cada componente principal. Los valores más altos indican que esa variable influye más en ese eje.

| Variable | PC1 | PC2 | PC3 | PC4 | PC5 | PC6 | PC7 | PC8 | PC9 | PC10 | PC11 | PC12 | PC13 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Alcohol | 0.001659 | 0.001203 | 0.016874 | 0.141447 | -0.020337 | 0.194120 | 0.923280 | 0.284821 | -0.086601 | -0.002245 | -0.014972 | -0.015651 | 0.008029 |
| Malic acid | -0.000681 | 0.002155 | 0.122003 | 0.160390 | 0.612883 | 0.742473 | -0.150110 | -0.064674 | -0.015662 | -0.018509 | -0.023188 | 0.067296 | -0.011090 |
| Ash | 0.000195 | 0.004594 | 0.051987 | -0.009773 | -0.020176 | 0.041753 | 0.045010 | -0.149340 | -0.073650 | -0.086800 | 0.954011 | -0.132063 | -0.173686 |
| Alcalinity of ash | -0.004671 | 0.026450 | 0.938593 | -0.330965 | -0.064352 | -0.024065 | 0.031527 | 0.015154 | -0.002045 | 0.003554 | -0.052822 | 0.005394 | 0.001940 |
| Magnesium | 0.017868 | 0.999344 | -0.029780 | -0.005394 | 0.006149 | -0.001924 | 0.001797 | -0.003552 | 0.001964 | -0.000041 | -0.003025 | 0.000621 | 0.002285 |
| Total phenols | 0.000990 | 0.000878 | -0.040485 | -0.074585 | -0.315245 | 0.278717 | -0.020186 | -0.177238 | -0.255673 | 0.847195 | 0.008802 | 0.003883 | -0.026691 |
| Flavanoids | 0.001567 | -0.000052 | -0.085443 | -0.169087 | -0.524761 | 0.433598 | -0.038869 | -0.248117 | -0.378307 | -0.520138 | -0.133205 | -0.037488 | 0.069599 |
| Nonflavanoid phenols | -0.000123 | -0.001354 | 0.013511 | 0.010806 | 0.029648 | -0.021953 | -0.004665 | 0.006498 | -0.036752 | 0.037713 | 0.199179 | 0.147552 | 0.966466 |
| Proanthocyanins | 0.000601 | 0.005004 | -0.024659 | -0.050121 | -0.251183 | 0.241884 | -0.309799 | 0.870433 | 0.051520 | 0.009723 | 0.135621 | -0.013119 | -0.017604 |
| Color intensity | 0.002327 | 0.015100 | 0.291398 | 0.878894 | -0.331747 | 0.002740 | -0.112837 | -0.081287 | 0.099029 | -0.023147 | -0.009820 | 0.050356 | -0.004633 |
| Hue | 0.000171 | -0.000763 | -0.025978 | -0.060035 | -0.051524 | -0.023776 | 0.030820 | -0.002952 | -0.033065 | -0.038470 | 0.097511 | 0.975562 | -0.166551 |
| OD280/OD315 of diluted wines | 0.000705 | -0.003495 | -0.070324 | -0.178200 | -0.260639 | 0.288913 | 0.101974 | -0.186715 | 0.873747 | 0.017017 | 0.028485 | 0.011630 | 0.044192 |
| Proline | 0.999823 | -0.017774 | 0.004529 | -0.003113 | 0.002299 | -0.001212 | -0.001076 | 0.000010 | 0.000073 | 0.000049 | -0.000240 | -0.000100 | 0.000036 |

### Cómo interpretar esta tabla

- En `PC1`, la variable con mayor peso es `Proline`, con 0.999823. Esto indica que este componente está casi exclusivamente asociado con la concentración de proline.
- En `PC2`, la variable dominante es `Magnesium`, con 0.999344. Esto significa que el segundo eje separa vinos según su contenido de magnesio.
- En `PC3`, la variable más influyente es `Alcalinity of ash`, con 0.938593.
- En `PC4`, la variable más influyente es `Color intensity`, con 0.878894.
- En `PC5`, `Malic acid` y `Flavanoids` tienen alta influencia, con 0.612883 y -0.524761 respectivamente.
- En `PC6`, `Malic acid` vuelve a dominar con 0.742473.
- En `PC7`, `Alcohol` destaca con 0.923280.
- En `PC8`, `Proanthocyanins` toma relevancia con 0.870433.
- En `PC9`, `OD280/OD315 of diluted wines` es dominante con 0.873747.
- En `PC10`, `Total phenols` es dominante con 0.847195.
- En `PC11`, `Ash` tiene la mayor carga con 0.954011.
- En `PC12`, `Hue` alcanza 0.975562.
- En `PC13`, `Nonflavanoid phenols` domina con 0.966466.

Esto muestra que cada componente principal no representa una sola variable en sí, sino una combinación lineal, aunque algunas variables tienen mucha más carga que otras en cada eje.

---

## 7.2. Tabla comparativa entre componentes principales

| Componente | Varianza explicada | % de varianza | % acumulado | Variable dominante | Carga dominante | Interpretación práctica |
|---|---:|---:|---:|---|---:|---|
| PC1 | 0.998091230492 | 99.809123% | 99.809123% | Proline | 0.999823 | Eje de riqueza y estructura del vino |
| PC2 | 0.001735915625 | 0.173592% | 99.982715% | Magnesium | 0.999344 | Eje de contenido mineral |
| PC3 | 0.000094958958 | 0.009496% | 99.992211% | Alcalinity of ash | 0.938593 | Eje de alcalinidad y perfil de ceniza |
| PC4 | 0.000050217356 | 0.005022% | 99.997232% | Color intensity | 0.878894 | Eje de intensidad de color |
| PC5 | 0.000012363685 | 0.001236% | 99.998469% | Malic acid | 0.612883 | Eje de acidez y polifenoles |
| PC6 | 0.000008462130 | 0.000846% | 99.999315% | Malic acid | 0.742473 | Eje de acidez y composición de ácido málico |
| PC7 | 0.000002806815 | 0.000281% | 99.999596% | Alcohol | 0.923280 | Eje de alcohol y perfil fermentativo |
| PC8 | 0.000001523081 | 0.000152% | 99.999748% | Proanthocyanins | 0.870433 | Eje de taninos y proantocianidinas |
| PC9 | 0.000001127830 | 0.000113% | 99.999861% | OD280/OD315 of diluted wines | 0.873747 | Eje de densidad y claridad del vino |
| PC10 | 0.000000721416 | 0.000072% | 99.999933% | Total phenols | 0.847195 | Eje de compuestos fenólicos |
| PC11 | 0.000000378060 | 0.000038% | 99.999971% | Ash | 0.954011 | Eje de ceniza y estructura |
| PC12 | 0.000000212014 | 0.000021% | 99.999992% | Hue | 0.975562 | Eje de matiz del vino |
| PC13 | 0.000000082539 | 0.000008% | 100.000000% | Nonflavanoid phenols | 0.966466 | Eje residual de menor relevancia |

Esta tabla sirve para comparar de forma directa qué tan importante es cada eje principal y cuál es la variable más representativa de cada uno. La conclusión más importante es que `PC1` domina completamente la variación del dataset, mientras que los demás componentes tienen una contribución marginal.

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
