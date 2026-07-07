"""
Module 12: NumPy for Machine Learning
ML: feature matrices, preprocessing, scaling, normalization, one-hot encoding
"""
import numpy as np

print("="*60)
print("MODULE 12: NUMPY FOR MACHINE LEARNING")
print("="*60)

rng = np.random.default_rng(42)

# 1. Feature matrix and target vector
print("\n--- Feature Matrices ---")
n_samples = 1000
X = np.zeros((n_samples, 4))
X[:, 0] = rng.integers(1, 6, n_samples)
X[:, 1] = rng.normal(1500, 400, n_samples)
X[:, 2] = rng.normal(0.25, 0.1, n_samples)
X[:, 3] = rng.exponential(30, n_samples)

true_weights = np.array([50000, 100, 80000, -2000])
intercept = 20000
y = intercept + X @ true_weights + rng.normal(0, 20000, n_samples)
print(f"Feature matrix: {X.shape}")
print(f"Target: {y.shape}")
print(f"Price range: ${y.min():,.0f} - ${y.max():,.0f}")

# 2. Train/test split
print("\n--- Train/Test Split ---")

def train_test_split(X, y, test_size=0.2, random_state=None):
    n = X.shape[0]
    n_test = int(n * test_size)
    rng = np.random.default_rng(random_state) if random_state else np.random.default_rng()
    indices = rng.permutation(n)
    test_idx = indices[:n_test]
    train_idx = indices[n_test:]
    return (X[train_idx], X[test_idx], y[train_idx], y[test_idx])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")

# 3. Standard scaling
print("\n--- Standard Scaling ---")

class StandardScaler:
    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ == 0] = 1
        return self
    def transform(self, X):
        return (X - self.mean_) / self.std_
    def fit_transform(self, X):
        return self.fit(X).transform(X)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print(f"Before: mean={X_train.mean(axis=0).round(1)}")
print(f"After: mean={X_train_scaled.mean(axis=0).round(4)}")
print(f"After: std={X_train_scaled.std(axis=0).round(4)}")

# 4. MinMax scaling
print("\n--- MinMax Scaling ---")

class MinMaxScaler:
    def __init__(self, feature_range=(0, 1)):
        self.min_, self.max_ = feature_range
    def fit(self, X):
        self.data_min_ = X.min(axis=0)
        self.data_max_ = X.max(axis=0)
        self.data_range_ = np.where(self.data_max_ - self.data_min_ == 0, 1, self.data_max_ - self.data_min_)
        return self
    def transform(self, X):
        X_std = (X - self.data_min_) / self.data_range_
        return X_std * (self.max_ - self.min_) + self.min_

mm = MinMaxScaler()
X_train_mm = mm.fit_transform(X_train)
print(f"MinMax range: [{X_train_mm.min():.2f}, {X_train_mm.max():.2f}]")

# 5. One-hot encoding
print("\n--- One-Hot Encoding ---")

def one_hot_encode(y, num_classes=None):
    if num_classes is None:
        num_classes = y.max() + 1
    n = len(y)
    encoded = np.zeros((n, num_classes), dtype=np.float32)
    encoded[np.arange(n), y] = 1.0
    return encoded

categories = np.array([0, 1, 2, 1, 0, 2, 1, 0])
encoded = one_hot_encode(categories)
print("Labels:", categories)
print("One-hot:\n", encoded)

# 6. Missing value handling
print("\n--- Missing Value Handling ---")
X_missing = X.copy()
missing_mask = rng.random(X.shape) < 0.05
X_missing[missing_mask] = np.nan
print(f"Missing values per feature: {np.isnan(X_missing).sum(axis=0)}")

def mean_imputation_vectorized(X):
    col_means = np.nanmean(X, axis=0, keepdims=True)
    return np.where(np.isnan(X), col_means, X)

X_imputed = mean_imputation_vectorized(X_missing)
print(f"NaN after imputation: {np.isnan(X_imputed).sum()}")

# 7. Linear Regression via Normal Equation
print("\n--- Linear Regression ---")

class LinearRegressionNormal:
    def fit(self, X, y):
        X_design = np.concatenate([np.ones((X.shape[0], 1)), X], axis=1)
        XtX = X_design.T @ X_design
        Xty = X_design.T @ y
        self.theta_ = np.linalg.solve(XtX, Xty)
        return self
    def predict(self, X):
        X_design = np.concatenate([np.ones((X.shape[0], 1)), X], axis=1)
        return X_design @ self.theta_

model = LinearRegressionNormal()
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)

# Evaluation metrics
def regression_metrics(y_true, y_pred):
    residuals = y_true - y_pred
    mse = np.mean(residuals ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(residuals))
    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot
    return {'MSE': mse, 'RMSE': rmse, 'MAE': mae, 'R2': r2}

metrics = regression_metrics(y_test, y_pred)
for name, value in metrics.items():
    print(f"  {name:10s}: {value:,.2f}")

# 8. Gradient Descent
print("\n--- Gradient Descent ---")

class LinearRegressionGD:
    def __init__(self, learning_rate=0.01, n_iterations=1000):
        self.lr = learning_rate
        self.n_iter = n_iterations
        self.history = []
    def fit(self, X, y):
        n = X.shape[0]
        X_design = np.concatenate([np.ones((n, 1)), X], axis=1)
        self.theta_ = np.zeros(X_design.shape[1])
        for i in range(self.n_iter):
            y_pred = X_design @ self.theta_
            error = y_pred - y
            gradient = (2.0 / n) * X_design.T @ error
            self.theta_ -= self.lr * gradient
            loss = np.mean(error ** 2)
            self.history.append(loss)
        return self
    def predict(self, X):
        X_design = np.concatenate([np.ones((X.shape[0], 1)), X], axis=1)
        return X_design @ self.theta_

model_gd = LinearRegressionGD(learning_rate=0.1, n_iterations=500)
model_gd.fit(X_train_scaled, y_train)
y_pred_gd = model_gd.predict(X_test_scaled)
print(f"GD final loss: {model_gd.history[-1]:,.2f}")
print(f"GD R2: {regression_metrics(y_test, y_pred_gd)['R2']:.4f}")

# 9. PCA via SVD
print("\n--- PCA via SVD ---")

class PCA:
    def __init__(self, n_components=None):
        self.n_components = n_components
    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        X_centered = X - self.mean_
        self.U_, self.S_, self.Vt_ = np.linalg.svd(X_centered, full_matrices=False)
        n = X.shape[0]
        self.explained_variance_ = self.S_**2 / (n - 1)
        total_var = self.explained_variance_.sum()
        self.explained_variance_ratio_ = self.explained_variance_ / total_var
        self.cumulative_explained_variance_ = np.cumsum(self.explained_variance_ratio_)
        if self.n_components is None:
            self.n_components = X.shape[1]
        self.components_ = self.Vt_[:self.n_components]
        return self
    def transform(self, X):
        X_centered = X - self.mean_
        return X_centered @ self.components_.T

# Generate correlated data
base = rng.normal(0, 1, 500)
X_pca = np.column_stack([
    base + rng.normal(0, 0.3, 500),
    base * 0.5 + rng.normal(0, 0.3, 500),
    -base * 0.7 + rng.normal(0, 0.2, 500),
    rng.normal(0, 1, 500),
    rng.normal(0, 1, 500),
])

pca = PCA(n_components=3)
X_pca_t = pca.fit_transform(X_pca)
print(f"Explained variance ratio: {pca.explained_variance_ratio_[:5].round(4)}")
print(f"Cumulative: {pca.cumulative_explained_variance_[:5].round(4)}")
n_90 = np.argmax(pca.cumulative_explained_variance_ >= 0.90) + 1
print(f"Components for 90% variance: {n_90}")

print("\nModule 12 complete!")
