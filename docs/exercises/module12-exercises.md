# Module 12: NumPy for Machine Learning — Exercises

## Exercise 1: Feature Matrix Creation
Create a feature matrix of shape `(100, 5)` with random values drawn from a standard normal distribution.

```{admonition} Tip
:class: tip
`np.random.randn(100, 5)` creates 100 samples with 5 features each.
```

**Expected output:**
```
Feature matrix shape: (100, 5)
Mean of all values: -0.01
Std of all values: 1.02
```

## Exercise 2: Train/Test Split
Given `X = np.random.rand(200, 10)` and `y = np.random.randint(0, 2, 200)`, perform a manual 80/20 train/test split using integer indexing.

```{admonition} Tip
:class: tip
`idx = np.random.permutation(200)`; split at `int(200 * 0.8)`. Use `X[train_idx]` and `X[test_idx]`.
```

**Expected output:**
```
Train X shape: (160, 10)
Test X shape: (40, 10)
Train y shape: (160,)
Test y shape: (40,)
```

## Exercise 3: Min-Max Normalization
Given `X = np.random.rand(100, 5) * 100`, normalize each feature to the range [0, 1] using min-max scaling.

```{admonition} Tip
:class: tip
`X_norm = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0))`.
```

**Expected output:**
```
Original range: [0.2, 99.8]
Normalized range: [0.0, 1.0]
First feature min: 0.0
First feature max: 1.0
```

## Exercise 4: Standardization (Z-Score)
Standardize the same `X` by subtracting the mean and dividing by the standard deviation for each feature.

```{admonition} Tip
:class: tip
`X_std = (X - X.mean(axis=0)) / X.std(axis=0)`.
```

**Expected output:**
```
After standardization:
Mean of each feature: ~0.0
Std of each feature: ~1.0
```

## Exercise 5: One-Hot Encoding
Given `y = np.array([0, 1, 2, 1, 0, 2, 1, 0, 1])`, create a one-hot encoded matrix of shape `(9, 3)`.

```{admonition} Tip
:class: tip
Use `np.eye(3)[y]` for a clean one-hot encoding.
```

**Expected output:**
```
[[1. 0. 0.]
 [0. 1. 0.]
 [0. 0. 1.]
 [0. 1. 0.]
 [1. 0. 0.]
 [0. 0. 1.]
 [0. 1. 0.]
 [1. 0. 0.]
 [0. 1. 0.]]
```

## Exercise 6: Sigmoid Function
Implement the sigmoid function `sigmoid(x) = 1 / (1 + exp(-x))` and apply it to `z = np.linspace(-10, 10, 100)`.

```{admonition} Tip
:class: tip
Use `np.exp` for element-wise exponential.
```

**Expected output:**
```
sigmoid(-10) ≈ 0.000045
sigmoid(0)   = 0.5
sigmoid(10)  ≈ 0.999955
```

## Exercise 7: Mean Squared Error
Given `y_true = np.array([3, -0.5, 2, 7])` and `y_pred = np.array([2.5, 0.0, 2, 8])`, compute the Mean Squared Error.

```{admonition} Tip
:class: tip
`MSE = np.mean((y_true - y_pred)**2)`.
```

**Expected output:**
```
MSE: 0.375
```

## Exercise 8: Binary Cross-Entropy Loss
Given true labels `y = np.array([1, 0, 1, 0])` and predicted probabilities `p = np.array([0.9, 0.1, 0.8, 0.3])`, compute the binary cross-entropy: `-1/N * sum(y * log(p) + (1-y) * log(1-p))`.

```{admonition} Tip
:class: tip
Use `np.log()`. Add a small epsilon like `1e-15` inside the log to avoid log(0).
```

**Expected output:**
```
Binary cross-entropy: 0.235
```

## Exercise 9: Gradient Descent — One Step
Given `X = np.array([[1, 1], [1, 2], [1, 3], [1, 4]])`, `y = np.array([2, 4, 6, 8])`, `w = np.array([0.0, 0.0])`, and learning rate `lr = 0.01`, perform one step of gradient descent: `w = w - lr * (2/N) * X.T @ (X @ w - y)`.

```{admonition} Tip
:class: tip
This is the gradient of MSE. Compute prediction, error, gradient, then update.
```

**Expected output:**
```
After 1 step:
w = [0.035 0.07 ]
MSE = 24.97
```

## Exercise 10: Challenge — Mini-Batch Generator
Create a generator function `minibatch(X, y, batch_size=32)` that yields random mini-batches of data for training. Test it on `X = np.random.rand(1000, 20)` and `y = np.random.rand(1000)`.

```{admonition} Tip
:class: tip
Shuffle indices with `np.random.permutation`, then slice batches from start index to start+batch_size.
```

**Expected output:**
```
Total batches: 32
Batch 1 X shape: (32, 20)
Batch 1 y shape: (32,)
Last batch X shape: (8, 20) — handles leftover samples
```
