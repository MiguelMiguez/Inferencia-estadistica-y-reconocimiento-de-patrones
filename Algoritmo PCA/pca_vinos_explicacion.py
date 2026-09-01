import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Carga de datos
ruta = 'Wine.csv'
df = pd.read_csv(ruta)
features = [
    'Alcohol', 'Malic acid', 'Ash', 'Alcalinity of ash', 'Magnesium',
    'Total phenols', 'Flavanoids', 'Nonflavanoid phenols',
    'Proanthocyanins', 'Color intensity', 'Hue',
    'OD280/OD315 of diluted wines', 'Proline'
]
X = df[features]
y = df['Class']

# 1) Gráfico original: Alcohol vs Color intensity
fig, ax = plt.subplots(figsize=(8, 6))
for clase in [1, 2, 3]:
    subset = df[df['Class'] == clase]
    ax.scatter(subset['Alcohol'], subset['Color intensity'], label=f'Clase {clase}', alpha=0.75)
ax.set_title('Vinos: Alcohol vs intensidad de color')
ax.set_xlabel('Alcohol')
ax.set_ylabel('Color intensity')
ax.legend()
fig.tight_layout()
fig.savefig('pca_01_datos_originales.png', dpi=200)
plt.close(fig)

# 2) PCA sin escalar
pca = PCA(n_components=2)
T = pca.fit_transform(X)
fig, ax = plt.subplots(figsize=(8, 6))
for clase in [1, 2, 3]:
    idx = y == clase
    ax.scatter(T[idx, 0], T[idx, 1], label=f'Clase {clase}', alpha=0.8)
ax.set_title('PCA sobre la base de vinos (sin escalar)')
ax.set_xlabel('Componente principal 1')
ax.set_ylabel('Componente principal 2')
ax.legend()
fig.tight_layout()
fig.savefig('pca_02_componentes_principales.png', dpi=200)
plt.close(fig)

# 3) Variance explained
fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(['PC1', 'PC2'], pca.explained_variance_ratio_, color=['#4C72B0', '#55A868'])
ax.set_title('Varianza explicada por cada componente principal')
ax.set_ylabel('Proporción de varianza')
ax.set_ylim(0, 1.05)
for i, v in enumerate(pca.explained_variance_ratio_):
    ax.text(i, v + 0.02, f'{v:.3f}', ha='center')
fig.tight_layout()
fig.savefig('pca_03_varianza_explicada.png', dpi=200)
plt.close(fig)

# 4) PCA con escalado
scaler = StandardScaler()
Xs = scaler.fit_transform(X)
pca_scaled = PCA(n_components=2)
Ts = pca_scaled.fit_transform(Xs)
fig, ax = plt.subplots(figsize=(8, 6))
for clase in [1, 2, 3]:
    idx = y == clase
    ax.scatter(Ts[idx, 0], Ts[idx, 1], label=f'Clase {clase}', alpha=0.8)
ax.set_title('PCA sobre la base de vinos (con StandardScaler)')
ax.set_xlabel('Componente principal 1')
ax.set_ylabel('Componente principal 2')
ax.legend()
fig.tight_layout()
fig.savefig('pca_04_pca_escalado.png', dpi=200)
plt.close(fig)

# 5) Cargas de las primeras dos componentes
loadings = pd.DataFrame(
    pca.components_.T,
    index=features,
    columns=['PC1', 'PC2']
)
print('--- Varianza explicada por cada componente ---')
print(pca.explained_variance_ratio_)
print('\n--- Suma de la varianza explicada por PC1 y PC2 ---')
print(pca.explained_variance_ratio_.sum())
print('\n--- Loadings de PC1 y PC2 ---')
print(loadings.round(4))
print('\n--- Conteo de clases ---')
print(df['Class'].value_counts().sort_index())

print('\nGráficos generados:')
print('pca_01_datos_originales.png')
print('pca_02_componentes_principales.png')
print('pca_03_varianza_explicada.png')
print('pca_04_pca_escalado.png')
