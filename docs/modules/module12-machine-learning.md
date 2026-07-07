---
title: "Module 12: NumPy for Machine Learning"
---

# Module 12: NumPy for Machine Learning

## Learning Objectives

- [ ] Construct feature matrices (design matrices) and target vectors
- [ ] Implement train/test splitting with NumPy
- [ ] Apply data scaling (MinMax, Standard) and normalization
- [ ] Perform one-hot encoding for categorical variables
- [ ] Handle missing values with masking and imputation
- [ ] Implement linear regression from scratch using the normal equation
- [ ] Implement gradient descent for linear models
- [ ] Compute evaluation metrics: MSE, RMSE, MAE, R-squared
- [ ] Build confusion matrices and classification metrics
- [ ] Implement PCA using SVD

---

## Feature Matrices and Target Vectors

In machine learning, data is organized as a **feature matrix** $X \in \mathbb{R}^{n \times p}$ where $n$ is the number of samples and $p$ is the number of features, and a **target vector** $y \in \mathbb{R}^{n}$.

```python
import numpy as np

# Generate synthetic housing data
rng = np.random.default_rng(42)
n_samples = 1000

# Feature matrix: [bedrooms, sqft, lot_size, age]
X = np.zeros((n_samples, 4))
X[:, 0] = rng.integers(1, 6, n_samples)           # bedrooms: 1-5
X[:, 1] = rng.normal(1500, 400, n_samples)          # sqft
X[:, 2] = rng.normal(0.25, 0.1, n_samples)          # lot_size (acres)
X[:, 3] = rng.exponential(30, n_samples)             # age (years)

# Target: price = beta0 + beta1*beds + beta2*sqft + beta3*lot + beta4*age + noise
true_weights = np.array([50000, 100, 80000, -2000])  # coefficients
intercept = 20000
y = intercept + X @ true_weights + rng.normal(0, 20000, n_samples)

print(f"Feature matrix shape: {X.shape}")
print(f"Target vector shape: {y.shape}")
print(f"Feature names: bedrooms, sqft, lot_size, age")
print(f"Price range: ${y.min():,.0f} - ${y.max():,.0f}")
```

### Design Matrix Convention

Most ML implementations add a column of ones to the feature matrix for the bias term:

```python
# Add bias column (column of ones)
X_with_bias = np.concatenate([np.ones((n_samples, 1)), X], axis=1)
print(f"Design matrix shape: {X_with_bias.shape}")
# Now: y = X_with_bias @ theta, where theta[0] = intercept
```

```{admonition} note
:class: note
The design matrix notation $\mathbf{X} = [\mathbf{1} \; \mathbf{x}_1 \; \mathbf{x}_2 \; ... \; \mathbf{x}_p]$ allows the linear model to be written compactly as $\mathbf{y} = \mathbf{X}\boldsymbol{\theta}$ where $\boldsymbol{\theta} = [\theta_0, \theta_1, ..., \theta_p]^T$.
```

---

## Train/Test Split

Splitting data into training and testing sets prevents overfitting and provides an unbiased evaluation.

```python
def train_test_split(X, y, test_size=0.2, random_state=None):
    """Split arrays into train and test subsets."""
    n = X.shape[0]
    n_test = int(n * test_size)

    if random_state is not None:
        rng = np.random.default_rng(random_state)
    else:
        rng = np.random.default_rng()

    indices = rng.permutation(n)
    test_idx = indices[:n_test]
    train_idx = indices[n_test:]

    return (X[train_idx], X[test_idx],
            y[train_idx], y[test_idx])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training set: {X_train.shape[0]} samples")
print(f"Test set:     {X_test.shape[0]} samples")
print(f"Train price range: ${y_train.min():,.0f} - ${y_train.max():,.0f}")
print(f"Test price range:  ${y_test.min():,.0f} - ${y_test.max():,.0f}")
```

### Stratified Split for Classification

For classification problems, maintain class proportions:

```python
def stratified_split(y, test_size=0.2, random_state=None):
    """Stratified train/test split preserving class proportions."""
    classes = np.unique(y)
    train_idx, test_idx = [], []

    rng = np.random.default_rng(random_state) if random_state else np.random.default_rng()

    for cls in classes:
        cls_idx = np.where(y == cls)[0]
        n_cls = len(cls_idx)
        n_test_cls = int(n_cls * test_size)

        perm = rng.permutation(cls_idx)
        test_idx.extend(perm[:n_test_cls])
        train_idx.extend(perm[n_test_cls:])

    return np.array(train_idx), np.array(test_idx)

# Example
y_class = np.array([0]*80 + [1]*20)  # imbalanced
train_i, test_i = stratified_split(y_class, test_size=0.2, random_state=42)
print(f"Train class distribution: {np.bincount(y_class[train_i])}")
print(f"Test class distribution:  {np.bincount(y_class[test_i])}")
```

```{admonition} warning
:class: warning
Never use data from the test set for any training decisions, including scaling parameters. Compute means, standard deviations, and min/max values **only** on the training data, then apply those same parameters to the test set to avoid data leakage.
```

---

## Data Preprocessing

### Standard Scaling (Z-score)

Transforms data to have zero mean and unit variance:

$$
x_{\text{scaled}} = \frac{x - \mu}{\sigma}
$$

```python
class StandardScaler:
    """Standardize features by removing mean and scaling to unit variance."""
    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ == 0] = 1  # avoid division by zero
        return self

    def transform(self, X):
        return (X - self.mean_) / self.std_

    def fit_transform(self, X):
        return self.fit(X).transform(X)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Before scaling - mean: {X_train.mean(axis=0).round(1)}")
print(f"After scaling  - mean: {X_train_scaled.mean(axis=0).round(4)}")
print(f"After scaling  - std:  {X_train_scaled.std(axis=0).round(4)}")
```

### MinMax Scaling

Scales features to a fixed range, typically [0, 1]:

$$
x_{\text{scaled}} = \frac{x - x_{\min}}{x_{\max} - x_{\min}}
$$

```python
class MinMaxScaler:
    """Scale features to a given range, default [0, 1]."""
    def __init__(self, feature_range=(0, 1)):
        self.min_, self.max_ = feature_range

    def fit(self, X):
        self.data_min_ = X.min(axis=0)
        self.data_max_ = X.max(axis=0)
        self.data_range_ = self.data_max_ - self.data_min_
        self.data_range_[self.data_range_ == 0] = 1
        return self

    def transform(self, X):
        X_std = (X - self.data_min_) / self.data_range_
        return X_std * (self.max_ - self.min_) + self.min_

mm_scaler = MinMaxScaler()
X_train_mm = mm_scaler.fit_transform(X_train)
print(f"MinMax range: [{X_train_mm.min():.2f}, {X_train_mm.max():.2f}]")
```

### L2 Normalization

Normalizes each sample to unit norm (useful for text data and distance-based algorithms):

$$
\mathbf{x}_{\text{norm}} = \frac{\mathbf{x}}{\|\mathbf{x}\|_2}
$$

```python
def l2_normalize(X):
    """Normalize each sample to unit L2 norm."""
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return X / norms

X_norm = l2_normalize(X_train_scaled)
sample_norms = np.linalg.norm(X_norm, axis=1)
print(f"Sample norms after L2 normalization: min={sample_norms.min():.4f}, max={sample_norms.max():.4f}")
```

```{admonition} tip
:class: tip
When to use each scaling method:
- **StandardScaler**: Default choice for most models (linear regression, SVM, neural networks)
- **MinMaxScaler**: When you need bounded ranges (neural networks with sigmoid output, image pixels)
- **L2 Normalization**: Text classification, clustering with cosine distance, when magnitude is irrelevant
```

---

## One-Hot Encoding

Converts categorical variables into binary (0/1) indicator columns:

```python
def one_hot_encode(y, num_classes=None):
    """Convert integer labels to one-hot encoded matrix."""
    if num_classes is None:
        num_classes = y.max() + 1

    n = len(y)
    encoded = np.zeros((n, num_classes), dtype=np.float32)
    encoded[np.arange(n), y] = 1.0
    return encoded

# Example
categories = np.array([0, 1, 2, 1, 0, 2, 1, 0])
encoded = one_hot_encode(categories)
print("Original labels:", categories)
print("One-hot encoded:")
print(encoded)

# For string categories
from_strings = np.array(['forest', 'urban', 'water', 'forest', 'agriculture'])
unique = np.unique(from_strings)
label_to_int = {label: i for i, label in enumerate(unique)}
int_labels = np.array([label_to_int[label] for label in from_strings])
encoded_strings = one_hot_encode(int_labels, len(unique))

print(f"\nString categories: {from_strings}")
print(f"Mapped to integers: {int_labels}")
print("One-hot encoded:")
print(encoded_strings)
```

```{admonition} warning
:class: warning
One-hot encoding creates $k$ columns for $k$ categories, which can blow up memory for high-cardinality features. For features with many categories (e.g., ZIP codes, 40,000+), consider feature hashing or target encoding instead.
```

---

## Handling Missing Values

Real-world data invariably contains missing values. NumPy represents them as `np.nan`.

```python
# Introduce missing values
X_missing = X.copy()
missing_mask = rng.random(X.shape) < 0.05  # 5% missing
X_missing[missing_mask] = np.nan

# Count missing values per feature
n_missing = np.isnan(X_missing).sum(axis=0)
print(f"Missing values per feature: {n_missing}")
```

### Detection Strategies

```python
# Check for NaN presence
has_nan = np.isnan(X_missing).any()
print(f"Contains NaN: {has_nan}")

# Boolean mask of valid rows
valid_rows = ~np.isnan(X_missing).any(axis=1)
print(f"Complete cases: {valid_rows.sum()} / {X_missing.shape[0]}")
```

### Mean/Median Imputation

```python
def mean_imputation(X):
    """Replace NaN values with the column mean."""
    X_imputed = X.copy()
    for col in range(X.shape[1]):
        col_data = X[:, col]
        mask = np.isnan(col_data)
        col_mean = np.nanmean(col_data)
        X_imputed[mask, col] = col_mean
    return X_imputed

X_imputed = mean_imputation(X_missing)
print(f"NaN after imputation: {np.isnan(X_imputed).sum()}")

# Vectorized version (broadcasting)
def mean_imputation_vectorized(X):
    """Vectorized mean imputation."""
    col_means = np.nanmean(X, axis=0, keepdims=True)
    return np.where(np.isnan(X), col_means, X)

X_imputed_v = mean_imputation_vectorized(X_missing)
print(f"Vectorized - NaN after imputation: {np.isnan(X_imputed_v).sum()}")
```

### Masked Arrays for Missing Data

NumPy provides `np.ma.MaskedArray` for computations with missing data:

```python
# Create masked array
mask = np.isnan(X_missing)
X_masked = np.ma.MaskedArray(X_missing, mask=mask)

# Operations automatically ignore masked values
col_means = X_masked.mean(axis=0)
col_stds = X_masked.std(axis=0)
print(f"Masked array means: {col_means}")
```

```{admonition} note
:class: note
For more sophisticated imputation (KNN imputation, MICE, iterative imputation), use `sklearn.impute`. NumPy's masked arrays are best for simple statistical imputation and exploratory analysis.
```

---

## Linear Regression from Scratch

### Normal Equation

The normal equation gives the closed-form solution for linear regression:

$$
\boldsymbol{\theta} = (\mathbf{X}^T \mathbf{X})^{-1} \mathbf{X}^T \mathbf{y}
$$

```python
class LinearRegressionNormal:
    """Linear regression using the normal equation."""
    def fit(self, X, y):
        # Add bias term
        X_design = np.concatenate([np.ones((X.shape[0], 1)), X], axis=1)

        # Normal equation: theta = (X^T X)^{-1} X^T y
        XtX = X_design.T @ X_design
        Xty = X_design.T @ y

        # Use np.linalg.solve instead of np.linalg.inv for numerical stability
        self.theta_ = np.linalg.solve(XtX, Xty)
        return self

    def predict(self, X):
        X_design = np.concatenate([np.ones((X.shape[0], 1)), X], axis=1)
        return X_design @ self.theta_

model_norm = LinearRegressionNormal()
model_norm.fit(X_train, y_train)
y_pred_norm = model_norm.predict(X_test)

print("Normal equation coefficients:")
print(f"  Intercept: {model_norm.theta_[0]:,.2f}")
for i, name in enumerate(['bedrooms', 'sqft', 'lot_size', 'age']):
    print(f"  {name}: {model_norm.theta_[i+1]:,.2f}")
```

```{admonition} danger
:class: danger
The normal equation requires computing $(\mathbf{X}^T \mathbf{X})^{-1}$, which is $O(p^3)$ and can be numerically unstable when features are correlated (multicollinearity). For $p > 10,000$ features, gradient descent is preferred. For ill-conditioned matrices, use `np.linalg.lstsq` or add regularization.
```

### Using SVD for Numerical Stability

A more numerically stable approach uses the SVD decomposition:

```python
class LinearRegressionSVD:
    """Linear regression using SVD decomposition."""
    def fit(self, X, y):
        X_design = np.concatenate([np.ones((X.shape[0], 1)), X], axis=1)

        # SVD: X = U * S * V^T
        U, S, Vt = np.linalg.svd(X_design, full_matrices=False)

        # Solve: theta = V * S^{-1} * U^T * y
        # Safe inverse with small value regularization
        S_inv = np.where(S > 1e-10, 1.0 / S, 0)
        self.theta_ = Vt.T @ (S_inv * (U.T @ y))
        return self

    def predict(self, X):
        X_design = np.concatenate([np.ones((X.shape[0], 1)), X], axis=1)
        return X_design @ self.theta_

model_svd = LinearRegressionSVD()
model_svd.fit(X_train, y_train)
print(f"SVD coefficients match normal eq: {np.allclose(model_norm.theta_, model_svd.theta_)}")
```

---

## Gradient Descent

Gradient descent iteratively minimizes the cost function by moving in the direction of steepest descent:

$$
\theta_{t+1} = \theta_t - \alpha \nabla J(\theta_t)
$$

For linear regression with MSE cost:

$$
\nabla J(\theta) = \frac{2}{n} \mathbf{X}^T (\mathbf{X}\theta - \mathbf{y})
$$

```python
class LinearRegressionGD:
    """Linear regression using batch gradient descent."""
    def __init__(self, learning_rate=0.01, n_iterations=1000, tol=1e-6):
        self.lr = learning_rate
        self.n_iter = n_iterations
        self.tol = tol
        self.history_ = {'loss': []}

    def fit(self, X, y):
        n = X.shape[0]
        X_design = np.concatenate([np.ones((n, 1)), X], axis=1)
        p = X_design.shape[1]
        self.theta_ = np.zeros(p)

        for i in range(self.n_iter):
            y_pred = X_design @ self.theta_
            error = y_pred - y

            # Gradient: (2/n) * X^T * error
            gradient = (2.0 / n) * X_design.T @ error

            # Update
            self.theta_ -= self.lr * gradient

            # Loss tracking
            loss = np.mean(error ** 2)
            self.history_['loss'].append(loss)

            # Convergence check
            if i > 0 and abs(self.history_['loss'][-2] - loss) < self.tol:
                print(f"Converged at iteration {i}")
                break

        return self

    def predict(self, X):
        X_design = np.concatenate([np.ones((X.shape[0], 1)), X], axis=1)
        return X_design @ self.theta_

# Scale features for gradient descent
scaler_gd = StandardScaler()
X_train_gd = scaler_gd.fit_transform(X_train)
X_test_gd = scaler_gd.transform(X_test)

model_gd = LinearRegressionGD(learning_rate=0.1, n_iterations=1000)
model_gd.fit(X_train_gd, y_train)
y_pred_gd = model_gd.predict(X_test_gd)

print(f"GD converged in {len(model_gd.history_['loss'])} iterations")
print(f"Final loss: {model_gd.history_['loss'][-1]:,.2f}")
```

### Learning Rate Visualization

```python
def test_learning_rates(X, y, rates, n_iter=100):
    """Test different learning rates for gradient descent."""
    results = []
    for lr in rates:
        model = LinearRegressionGD(learning_rate=lr, n_iterations=n_iter)
        model.fit(X, y)
        results.append({
            'lr': lr,
            'final_loss': model.history_['loss'][-1],
            'iterations': len(model.history_['loss'])
        })
    return results

rates = [0.001, 0.01, 0.05, 0.1, 0.5]
results = test_learning_rates(X_train_gd, y_train, rates, n_iter=200)
for r in results:
    print(f"  lr={r['lr']:.3f}: final loss={r['final_loss']:,.0f}, "
          f"iterations={r['iterations']}")
```

```{admonition} tip
:class: tip
Always scale features for gradient descent! Unscaled features create elongated contour lines in the cost function, causing gradient descent to oscillate and converge slowly. With standardized features, the contours become circular and convergence is much faster.
```

---

## Evaluation Metrics

### Regression Metrics

**Mean Squared Error (MSE):**

$$
\text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2
$$

**Root Mean Squared Error (RMSE):**

$$
\text{RMSE} = \sqrt{\text{MSE}}
$$

**Mean Absolute Error (MAE):**

$$
\text{MAE} = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i|
$$

**R-squared (Coefficient of Determination):**

$$
R^2 = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}
$$

```python
def regression_metrics(y_true, y_pred):
    """Compute all regression metrics."""
    residuals = y_true - y_pred
    n = len(y_true)

    mse = np.mean(residuals ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(residuals))

    # R-squared
    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot

    # Adjusted R-squared
    p = 4  # number of features
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)

    return {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'R2': r2,
        'Adjusted R2': adj_r2
    }

metrics = regression_metrics(y_test, y_pred_norm)
for name, value in metrics.items():
    print(f"  {name:15s}: {value:,.2f}")
```

### Classification Metrics

**Confusion Matrix:**

```python
def confusion_matrix(y_true, y_pred, num_classes=None):
    """Compute confusion matrix."""
    if num_classes is None:
        num_classes = max(y_true.max(), y_pred.max()) + 1

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm

def classification_metrics(y_true, y_pred, num_classes=None):
    """Compute precision, recall, and F1 score."""
    cm = confusion_matrix(y_true, y_pred, num_classes)
    num_classes = cm.shape[0]

    metrics = {}
    for c in range(num_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        tn = cm.sum() - tp - fp - fn

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        metrics[f'Class {c}'] = {
            'Precision': precision,
            'Recall': recall,
            'F1': f1,
            'Support': tp + fn
        }

    # Macro average
    metrics['Macro Avg'] = {
        'Precision': np.mean([m['Precision'] for m in metrics.values() if isinstance(m, dict)]),
        'Recall': np.mean([m['Recall'] for m in metrics.values() if isinstance(m, dict)]),
        'F1': np.mean([m['F1'] for m in metrics.values() if isinstance(m, dict)]),
    }

    return metrics

# Example with binary classification
y_true_bin = rng.integers(0, 2, 100)
y_pred_bin = rng.integers(0, 2, 100)

cm = confusion_matrix(y_true_bin, y_pred_bin, 2)
print("Confusion Matrix:")
print(cm)
print("\nClassification Metrics:")
clf_metrics = classification_metrics(y_true_bin, y_pred_bin, 2)
for label, vals in clf_metrics.items():
    if isinstance(vals, dict):
        print(f"  {label}: P={vals['Precision']:.3f}, R={vals['Recall']:.3f}, F1={vals['F1']:.3f}")
```

```{admonition} note
:class: note
For multi-class classification, use **macro averaging** (unweighted mean per class) when classes are balanced, and **weighted averaging** (weighted by support) when classes are imbalanced. The macro F1 treats all classes equally regardless of frequency.
```

---

## PCA Implementation Using SVD

Principal Component Analysis (PCA) reduces dimensionality by finding the directions of maximum variance:

1. Center the data
2. Compute SVD: $\mathbf{X} = \mathbf{U} \mathbf{\Sigma} \mathbf{V}^T$
3. Principal components are the columns of $\mathbf{V}$
4. Projected data: $\mathbf{Z} = \mathbf{X} \mathbf{V}_k$

```python
class PCA:
    """Principal Component Analysis using SVD."""
    def __init__(self, n_components=None, whiten=False):
        self.n_components = n_components
        self.whiten = whiten

    def fit(self, X):
        # Center the data
        self.mean_ = X.mean(axis=0)
        X_centered = X - self.mean_

        # SVD
        self.U_, self.S_, self.Vt_ = np.linalg.svd(X_centered, full_matrices=False)

        # Explained variance
        n = X.shape[0]
        self.explained_variance_ = self.S_**2 / (n - 1)
        total_var = self.explained_variance_.sum()
        self.explained_variance_ratio_ = self.explained_variance_ / total_var
        self.cumulative_explained_variance_ = np.cumsum(self.explained_variance_ratio_)

        # Select components
        if self.n_components is None:
            self.n_components = X.shape[1]
        self.components_ = self.Vt_[:self.n_components]

        return self

    def transform(self, X):
        X_centered = X - self.mean_
        X_pca = X_centered @ self.components_.T

        if self.whiten:
            X_pca /= np.sqrt(self.explained_variance_[:self.n_components])

        return X_pca

    def fit_transform(self, X):
        return self.fit(X).transform(X)

# Generate correlated data
rng = np.random.default_rng(42)
n_samples = 500

# Create data with known structure
base = rng.normal(0, 1, n_samples)
X_pca_data = np.column_stack([
    base + rng.normal(0, 0.3, n_samples),    # feature 1: correlated with base
    base * 0.5 + rng.normal(0, 0.3, n_samples),  # feature 2: correlated
    -base * 0.7 + rng.normal(0, 0.2, n_samples), # feature 3: anti-correlated
    rng.normal(0, 1, n_samples),             # feature 4: independent noise
    rng.normal(0, 1, n_samples),             # feature 5: independent noise
])

print(f"Original shape: {X_pca_data.shape}")
print(f"Correlation matrix (first 3 features):")
print(np.corrcoef(X_pca_data[:, :3], rowvar=False))

# Apply PCA
pca = PCA(n_components=3)
X_pca_transformed = pca.fit_transform(X_pca_data)

print(f"\nPCA transformed shape: {X_pca_transformed.shape}")
print(f"Explained variance ratio: {pca.explained_variance_ratio_[:5].round(4)}")
print(f"Cumulative explained variance: {pca.cumulative_explained_variance_[:5].round(4)}")

# Determine optimal components (90% variance)
n_90 = np.argmax(pca.cumulative_explained_variance_ >= 0.90) + 1
print(f"Components needed for 90% variance: {n_90}")
```

```{admonition} warning
:class: warning
Always center your data before PCA. Without centering, the first principal component will be dominated by the mean rather than the variance structure. In practice, also consider scaling (standardizing) the data if features are in different units.
```

### PCA for Data Visualization

```python
def pca_visualization(X, y=None, n_components=2):
    """Reduce to 2D for visualization."""
    pca_viz = PCA(n_components=n_components)
    X_2d = pca_viz.fit_transform(X)

    print(f"Explained variance in 2D: {pca_viz.explained_variance_ratio_[:2].sum():.2%}")

    if y is not None:
        # Separate by class (for colored scatter)
        classes = np.unique(y)
        for cls in classes:
            mask = y == cls
            cls_data = X_2d[mask]
            print(f"  Class {cls}: {len(cls_data)} points, "
                  f"center=({cls_data[:,0].mean():.2f}, {cls_data[:,1].mean():.2f})")

    return X_2d

# Example usage
y_labels = rng.integers(0, 3, X_pca_data.shape[0])
X_2d = pca_visualization(X_pca_data, y_labels, n_components=2)
```

---

## Mini Projects

### Project 1: House Price Data Preparation

```python
def prepare_house_data(n_samples=1000, random_state=42):
    """Generate and prepare a realistic housing dataset."""
    rng = np.random.default_rng(random_state)

    # Generate raw data
    data = {
        'bedrooms': rng.integers(1, 6, n_samples),
        'bathrooms': rng.integers(1, 4, n_samples),
        'sqft': rng.normal(1800, 500, n_samples),
        'lot_size': rng.exponential(0.3, n_samples),
        'year_built': rng.integers(1950, 2023, n_samples),
        'garage': rng.choice([0, 1, 2, 3], n_samples, p=[0.1, 0.3, 0.4, 0.2]),
        'fireplace': rng.integers(0, 2, n_samples),
        'pool': rng.choice([0, 1], n_samples, p=[0.85, 0.15]),
        'neighborhood': rng.choice([0, 1, 2], n_samples, p=[0.4, 0.35, 0.25])
    }

    # Create feature matrix
    X = np.column_stack(list(data.values()))
    feature_names = list(data.keys())

    # Generate target with realistic relationships
    y = (50000                               # base price
         + 20000 * data['bedrooms']           # bedrooms
         + 30 * (data['sqft'] - 1800)         # square footage above average
         + 50000 * data['lot_size']           # lot size
         - 500 * (2023 - data['year_built'])  # age penalty
         + 15000 * data['garage']             # garage value
         + 10000 * data['fireplace']          # fireplace
         + 40000 * data['pool']               # pool
         + 30000 * data['neighborhood']       # neighborhood quality
         + rng.normal(0, 25000, n_samples))

    y = np.maximum(y, 20000)  # minimum price floor

    return X, y, feature_names

# Prepare data
X_house, y_house, house_features = prepare_house_data()
print(f"Housing dataset: {X_house.shape}")
print(f"Features: {house_features}")
print(f"Price range: ${y_house.min():,.0f} - ${y_house.max():,.0f}")

# Split and scale
X_train_h, X_test_h, y_train_h, y_test_h = train_test_split(X_house, y_house, 0.2, 42)
scaler_h = StandardScaler()
X_train_h_scaled = scaler_h.fit_transform(X_train_h)
X_test_h_scaled = scaler_h.transform(X_test_h)

# Train model
model_h = LinearRegressionNormal()
model_h.fit(X_train_h_scaled, y_train_h)
y_pred_h = model_h.predict(X_test_h_scaled)

# Evaluate
metrics_h = regression_metrics(y_test_h, y_pred_h)
print(f"\nModel performance:")
for name, val in metrics_h.items():
    print(f"  {name:15s}: {val:,.2f}")
```

### Project 2: Classification Dataset Preparation

```python
def prepare_classification_data(n_samples=2000, random_state=42):
    """Generate a synthetic classification dataset with multiple features."""
    rng = np.random.default_rng(random_state)

    n_per_class = n_samples // 3

    # Generate three classes with different distributions
    class_0 = rng.multivariate_normal([2, 2], [[1, 0.5], [0.5, 1]], n_per_class)
    class_1 = rng.multivariate_normal([-2, -2], [[1, -0.3], [-0.3, 1]], n_per_class)
    class_2 = rng.multivariate_normal([3, -3], [[1.5, 0], [0, 1.5]], n_per_class)

    X_class = np.vstack([class_0, class_1, class_2])
    y_class = np.array([0]*n_per_class + [1]*n_per_class + [2]*n_per_class)

    # Add additional noisy features
    n_noise = 5
    noise_features = rng.normal(0, 1, (n_samples, n_noise))
    X_class = np.hstack([X_class, noise_features])

    # Shuffle
    indices = rng.permutation(n_samples)
    X_class = X_class[indices]
    y_class = y_class[indices]

    return X_class, y_class

X_clf, y_clf = prepare_classification_data()
print(f"Classification dataset: {X_clf.shape}")
print(f"Class distribution: {np.bincount(y_clf)}")

# PCA for visualization
X_clf_2d = pca_visualization(X_clf, y_clf, n_components=2)
```

---

## Common Mistakes

1. **Data leakage**: Computing scaling parameters on the full dataset before splitting. Always split first, then fit scaler on training data only.

2. **Not adding bias term**: Forgetting the column of ones in linear regression leads to a model forced through the origin.

3. **Using `np.linalg.inv` instead of `np.linalg.solve`**: The inverse is $O(n^3)$ and numerically unstable. `solve` uses LU decomposition and is both faster and more stable.

4. **Not scaling for gradient descent**: Gradient descent with unscaled features converges slowly or may diverge.

5. **Assuming one-hot encoding produces integer columns**: The result is float32/float64. This matters for memory in large datasets.

6. **Ignoring NaN propagation**: `np.mean` on an array with any NaN returns NaN. Use `np.nanmean`, `np.nansum`, etc.

7. **Not checking for multicollinearity**: High correlation between features makes $X^TX$ singular or ill-conditioned. Use SVD-based methods or add regularization.

---

## Performance Tips

- **Use `np.linalg.solve` over `np.linalg.inv`**: `solve` is 2-3x faster and more numerically stable for solving linear systems.
- **Prefer SVD for ill-conditioned problems**: When $X^TX$ is near-singular, SVD-based regression gives meaningful results where the normal equation fails.
- **Mini-batch gradient descent**: For large datasets (>100K samples), process in mini-batches:
  ```python
  def mini_batch_gradient(X, y, batch_size=128, lr=0.01, epochs=100):
      n = X.shape[0]
      for epoch in range(epochs):
          indices = rng.permutation(n)
          for start in range(0, n, batch_size):
              batch_idx = indices[start:start+batch_size]
              X_batch = X[batch_idx]
              y_batch = y[batch_idx]
              # Compute gradient and update
  ```
- **Use `np.newaxis` for broadcasting in distance computations**: Pairwise distances should never use explicit loops.
- **Memory efficiency with `float32`**: ML inference and gradient descent work fine with float32, halving memory and often improving cache performance.

---

## Review Questions

1. Why is it important to split data into training and test sets? What is data leakage?
2. How does the normal equation solve linear regression? What are its limitations?
3. Compare gradient descent with the normal equation. When would you use each?
4. What is the effect of learning rate on gradient descent convergence?
5. How does SVD-based PCA differ from eigendecomposition-based PCA? Which is more numerically stable?
6. What does R-squared measure? Why might it be misleading for non-linear models?
7. How would you handle missing categorical data differently from missing numerical data?
8. Why does one-hot encoding increase the feature space? What is the "dummy variable trap"?

---

## Summary

In this module, you learned:

- **Feature matrices and target vectors** form the fundamental data structure for ML with NumPy
- **Train/test splitting** with random and stratified approaches prevents evaluation bias
- **Data preprocessing**: StandardScaler, MinMaxScaler, L2 normalization, and one-hot encoding
- **Missing value handling** via imputation, masking, and NaN-aware functions
- **Linear regression** implemented via the normal equation, SVD, and gradient descent
- **Evaluation metrics**: MSE, RMSE, MAE, R-squared for regression; confusion matrix, precision, recall, F1 for classification
- **PCA for dimensionality reduction** using SVD decomposition
- **Practical workflows** for preparing real-world datasets for ML pipelines

---

## Practice Exercises

**Exercise 1:** Implement a `RidgeRegression` class that adds L2 regularization: $\boldsymbol{\theta} = (\mathbf{X}^T \mathbf{X} + \lambda \mathbf{I})^{-1} \mathbf{X}^T \mathbf{y}$. Compare its coefficients with ordinary linear regression on correlated data.

**Exercise 2:** Write a function `k_fold_cross_validation(X, y, k=5)` that splits data into k folds, trains on k-1 folds, and returns evaluation metrics for each fold.

**Exercise 3:** Implement logistic regression from scratch using gradient descent. The cost function is: $J(\theta) = -\frac{1}{n}\sum[y\log(\hat{y}) + (1-y)\log(1-\hat{y})]$.

**Exercise 4:** Create a synthetic dataset with 10% missing values. Compare mean imputation, median imputation, and row deletion. How does each affect the model's R-squared?

**Exercise 5:** Implement a function `polynomial_features(X, degree)` that generates polynomial features up to the specified degree. Test it on a non-linear synthetic dataset.

**Exercise 6:** Using the PCA implementation, find the minimum number of components needed to preserve 95% variance for datasets with 20, 50, 100, and 200 features. Plot the relationship.

**Exercise 7:** Implement the k-means clustering algorithm using only NumPy. Use broadcasting for the distance computation. Test on the synthetic classification dataset.
