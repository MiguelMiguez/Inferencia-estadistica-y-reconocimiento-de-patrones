"""
Naive Bayes Gaussiano aplicado al dataset de vinos (Wine.csv)
================================================================
Idea central (Teorema de Bayes):
    P(clase | datos) = P(datos | clase) * P(clase) / P(datos)
    posterior        = verosimilitud    * prior     / evidencia

"Naive" (ingenuo): asume que, condicionado a la clase, cada variable (feature)
es independiente del resto. Por eso la verosimilitud conjunta se puede separar
en un producto de verosimilitudes individuales:
    P(x_1,...,x_n | clase) = P(x_1|clase) * P(x_2|clase) * ... * P(x_n|clase)

"Gaussiano": como las variables son numéricas continuas, cada P(x_i | clase)
se modela con una campana normal N(media, varianza), estimada usando solo
los datos de entrenamiento que pertenecen a esa clase.

Para clasificar un dato nuevo, el algoritmo calcula el posterior de cada clase
y devuelve la clase con mayor probabilidad (no hace falta calcular la
evidencia P(datos) porque es la misma para todas las clases: solo afecta
la escala, no cuál es la más grande).
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

# Carga de datos (mismas 13 variables químicas que en el ejemplo de PCA)
ruta = os.path.join('..', 'Algoritmo PCA', 'Wine.csv')
df = pd.read_csv(ruta)
features = [
    'Alcohol', 'Malic acid', 'Ash', 'Alcalinity of ash', 'Magnesium',
    'Total phenols', 'Flavanoids', 'Nonflavanoid phenols',
    'Proanthocyanins', 'Color intensity', 'Hue',
    'OD280/OD315 of diluted wines', 'Proline'
]
X = df[features]
y = df['Class']

# 1) Separamos en train/test: el modelo aprende SOLO de train,
# y evaluamos qué tan bien generaliza midiendo el accuracy en test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# 2) Entrenamiento: fit() estima, para cada clase, el prior P(clase) y los
# parámetros (media, varianza) de la Gaussiana de cada una de las 13 variables
gnb = GaussianNB()
gnb.fit(X_train, y_train)

# 3) Predicción sobre test: para cada fila, calcula el posterior de las
# 3 clases y se queda con la de mayor probabilidad
y_pred = gnb.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print('--- Accuracy en test (13 variables) ---')
print(accuracy)

# 4) Los priors P(clase) son simplemente la frecuencia relativa de cada
# clase en el set de entrenamiento (cuántos ejemplos vimos de cada una)
print('\n--- Priors aprendidos por el modelo (gnb.class_prior_) ---')
print(gnb.class_prior_)
print('\n--- Frecuencias reales en y_train (deben coincidir) ---')
print((y_train.value_counts(normalize=True)).sort_index())

# 5) Parámetros de cada Gaussiana: una media y una varianza por (clase, variable).
# theta_ = medias, var_ = varianzas. Con esto se calcula P(x_i | clase) usando
# la fórmula de la densidad normal para cada variable
print('\n--- Medias por clase y variable (gnb.theta_) ---')
print(pd.DataFrame(gnb.theta_, columns=features))
print('\n--- Varianzas por clase y variable (gnb.var_) ---')
print(pd.DataFrame(gnb.var_, columns=features))

# 6) Probabilidades posteriores: para cada fila, P(clase | datos) normalizada
# para que las 3 probabilidades sumen 1. La clase predicha es la de mayor valor
print('\n--- Probabilidades posteriores de los primeros 10 datos de test ---')
print(pd.DataFrame(
    gnb.predict_proba(X_test[:10]),
    columns=['P(Clase 1)', 'P(Clase 2)', 'P(Clase 3)']
).round(4))

# 7) Repetimos el análisis usando solo 2 variables para poder graficar la
# frontera de decisión (con 13 variables no se puede visualizar directamente)
X2 = df[['Alcohol', 'Color intensity']]
X2_train, X2_test, y2_train, y2_test = train_test_split(
    X2, y, test_size=0.3, random_state=42
)
gnb2 = GaussianNB()
gnb2.fit(X2_train, y2_train)
y2_pred = gnb2.predict(X2_test)
accuracy_2vars = accuracy_score(y2_test, y2_pred)
print('\n--- Accuracy en test (solo Alcohol + Color intensity) ---')
print(accuracy_2vars)

# Generamos una grilla de puntos que cubre todo el rango de las 2 variables
# y le pedimos al modelo que clasifique cada punto de la grilla: así pintamos
# las regiones de decisión (dónde el modelo elegiría cada clase)
x_min, x_max = X2['Alcohol'].min() - 1, X2['Alcohol'].max() + 1
y_min, y_max = X2['Color intensity'].min() - 1, X2['Color intensity'].max() + 1
xx, yy = np.meshgrid(
    np.arange(x_min, x_max, 0.01),
    np.arange(y_min, y_max, 0.01)
)
Z = gnb2.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

fig, ax = plt.subplots(figsize=(8, 6))
ax.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.RdYlBu)
for clase in [1, 2, 3]:
    subset = df[df['Class'] == clase]
    ax.scatter(subset['Alcohol'], subset['Color intensity'], label=f'Clase {clase}', alpha=0.8)
ax.set_title('Naive Bayes Gaussiano: fronteras de decisión')
ax.set_xlabel('Alcohol')
ax.set_ylabel('Color intensity')
ax.legend()
fig.tight_layout()
fig.savefig('bayes_01_fronteras_decision.png', dpi=200)
plt.close(fig)

print('\nGráficos generados:')
print('bayes_01_fronteras_decision.png')
