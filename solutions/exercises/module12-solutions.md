# Module 12: NumPy for Machine Learning — Solutions

## Exercise 1: Feature Matrix Creation
```python
np.random.seed(42)
X = np.random.randn(100, 5)
print("Shape:", X.shape)
print(f"Mean: {X.mean():.2f}, Std: {X.std():.2f}")
```

## Exercise 2: Train/Test Split
```python
np.random.seed(42)
X = np.random.rand(200, 10); y = np.random.randint(0, 2, 200)
idx = np.random.permutation(200); split = int(200 * 0.8)
print(f"Train X: {X[idx[:split]].shape}, Test X: {X[idx[split:]].shape}")
```

## Exercise 3: Min-Max Normalization
```python
np.random.seed(42)
X = np.random.rand(100, 5) * 100
X_norm = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0))
print("Normalized range:", f"[{X_norm.min():.1f}, {X_norm.max():.1f}]")
```

## Exercise 4: Standardization (Z-Score)
```python
X_std = (X - X.mean(axis=0)) / X.std(axis=0)
print(f"Mean after: {X_std.mean(axis=0).round(4)}")
print(f"Std after: {X_std.std(axis=0).round(4)}")
```

## Exercise 5: One-Hot Encoding
```python
y = np.array([0, 1, 2, 1, 0, 2, 1, 0, 1])
one_hot = np.eye(3)[y]
print(one_hot)
```

## Exercise 6: Sigmoid Function
```python
z = np.linspace(-10, 10, 100)
sigmoid = 1 / (1 + np.exp(-z))
print(f"sigmoid(-10) ≈ {sigmoid[0]:.6f}")
print(f"sigmoid(0)   = {sigmoid[50]:.4f}")
print(f"sigmoid(10)  ≈ {sigmoid[-1]:.6f}")
```

## Exercise 7: Mean Squared Error
```python
y_true = np.array([3, -0.5, 2, 7]); y_pred = np.array([2.5, 0.0, 2, 8])
print("MSE:", np.mean((y_true - y_pred)**2))
```

## Exercise 8: Binary Cross-Entropy Loss
```python
y = np.array([1, 0, 1, 0]); p = np.array([0.9, 0.1, 0.8, 0.3])
eps = 1e-15
bce = -np.mean(y * np.log(p + eps) + (1-y) * np.log(1-p + eps))
print("Binary cross-entropy:", f"{bce:.3f}")
```

## Exercise 9: Gradient Descent — One Step
```python
X = np.array([[1, 1], [1, 2], [1, 3], [1, 4]]); y = np.array([2, 4, 6, 8])
w = np.array([0.0, 0.0]); lr = 0.01
pred = X @ w; error = pred - y
grad = (2/len(y)) * X.T @ error
w = w - lr * grad
print("w =", w)
print("MSE =", f"{np.mean((X @ w - y)**2):.2f}")
```

## Exercise 10: Challenge — Mini-Batch Generator
```python
def minibatch(X, y, batch_size=32):
    idx = np.random.permutation(len(X))
    for start in range(0, len(X), batch_size):
        batch = idx[start:start+batch_size]
        yield X[batch], y[batch]

np.random.seed(42)
X = np.random.rand(1000, 20); y = np.random.rand(1000)
batches = list(minibatch(X, y, 32))
print(f"Total batches: {len(batches)}")
print(f"Batch 1 X shape: {batches[0][0].shape}")
print(f"Last batch X shape: {batches[-1][0].shape}")
```
