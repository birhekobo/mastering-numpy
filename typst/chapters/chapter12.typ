#import "../macros.typ": code-block

== Feature Matrix
ML data is stored as `(n_samples, n_features)`:
```python
X = np.random.randn(100, 5)
y = np.random.randint(0, 2, 100)
```

== Train/Test Split
```python
idx = np.random.permutation(len(X))
split = int(0.8 * len(X))
X_train, X_test = X[idx[:split]], X[idx[split:]]
y_train, y_test = y[idx[:split]], y[idx[split:]]
```

== Normalization
- *Min-Max*: `(X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0))`
- *Z-score*: `(X - X.mean(axis=0)) / X.std(axis=0)`

== One-Hot Encoding
```python
np.eye(n_classes)[y]
```

== Common Loss Functions
```python
# Mean Squared Error
mse = np.mean((y_true - y_pred)**2)

# Binary Cross-Entropy
eps = 1e-15
bce = -np.mean(y * np.log(p + eps) + (1-y) * np.log(1-p + eps))

# RMSE
rmse = np.sqrt(np.mean((y_true - y_pred)**2))
```

== Gradient Descent Step
```python
pred = X @ w
error = pred - y
gradient = (2/len(y)) * X.T @ error
w = w - lr * gradient
```

== Linear Regression (Normal Equation)
```python
beta = np.linalg.inv(X.T @ X) @ X.T @ y
```

== Sigmoid Function
```python
def sigmoid(x):
    return 1 / (1 + np.exp(-x))
```
