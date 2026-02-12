# task13-aiml
import pandas as pd
from sklearn.datasets import load_digits

digits = load_digits()

X = digits.data
y = digits.target

df = pd.DataFrame(X)
df["target"] = y

df.to_csv("digits_dataset.csv", index=False)

print("Dataset saved as digits_dataset.csv")
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

data = pd.read_csv("digits_dataset.csv")

X = data.drop("target", axis=1)
y = data["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model_original = LogisticRegression(max_iter=5000)
model_original.fit(X_train_scaled, y_train)

y_pred_original = model_original.predict(X_test_scaled)
original_accuracy = accuracy_score(y_test, y_pred_original)

print("Accuracy without PCA:", original_accuracy)

pca = PCA()
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

explained_variance = np.cumsum(pca.explained_variance_ratio_)

plt.figure()
plt.plot(explained_variance)
plt.xlabel("Number of Components")
plt.ylabel("Cumulative Explained Variance")
plt.title("PCA - Explained Variance")
plt.show()

pca_30 = PCA(n_components=30)

X_train_30 = pca_30.fit_transform(X_train_scaled)
X_test_30 = pca_30.transform(X_test_scaled)

model_pca = LogisticRegression(max_iter=5000)
model_pca.fit(X_train_30, y_train)

y_pred_pca = model_pca.predict(X_test_30)
pca_accuracy = accuracy_score(y_test, y_pred_pca)

print("Accuracy with PCA (30 components):", pca_accuracy)

pca_2 = PCA(n_components=2)
X_2d = pca_2.fit_transform(X_train_scaled)

plt.figure()
plt.scatter(X_2d[:, 0], X_2d[:, 1], c=y_train)
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.title("2D PCA Visualization")
plt.show()
