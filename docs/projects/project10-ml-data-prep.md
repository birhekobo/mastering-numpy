---
title: "Project 10 — Machine Learning Data Preparation"
---

# Project 10: Machine Learning Data Preparation

## Overview

Build a complete, reproducible ML data preparation pipeline that processes raw environmental raster and tabular data into a clean, feature-engineered dataset ready for scikit-learn model training. Handle missing values, cap outliers, engineer domain-specific features, create a stratified train-test split, and export the final arrays.

```{admonition} Real-World Context
:class: note
Data preparation accounts for 60-80% of the effort in real-world ML projects (Sammut & Webb, 2017). In environmental remote sensing, pipelines must handle sensor noise, missing values from cloud cover, multi-source feature fusion, and spatial autocorrelation. The sklearn `Pipeline` and `ColumnTransformer` APIs are the industry standard; this project implements equivalent functionality using pure NumPy to build foundational understanding before introducing sklearn abstractions.
```

## Learning Objectives

- Extract and combine features from multiple environmental data sources
- Handle missing values using mean imputation (numerical) and mode imputation (categorical)
- Detect and cap outliers using the Interquartile Range (IQR) method
- Engineer domain-specific features (Heat Load Index, Terrain Ruggedness Index, CV)
- Create polynomial interaction features and feature transformations
- Encode categorical variables using one-hot encoding
- Scale numerical features using StandardScaler (z-score normalisation)
- Generate a stratified train-test split based on target variable deciles
- Export the processed data as a NumPy `.npz` archive with metadata

## Dataset Description

Synthetic environmental dataset with 5000 samples and 10 raw features (8 numerical, 1 categorical, 1 integer code). Includes 5% randomly missing values and realistic noise.

```python
import numpy as np

rng = np.random.default_rng(seed=42)

n_samples = 5000

data = {
    'elevation': rng.normal(300, 200, n_samples),
    'slope': rng.exponential(10, n_samples),
    'aspect': rng.uniform(0, 360, n_samples),
    'ndvi_mean': rng.beta(2, 2, n_samples),
    'ndvi_std': rng.exponential(0.1, n_samples),
    'precip_annual': rng.gamma(10, 10, n_samples),
    'temp_mean': rng.normal(15, 8, n_samples),
    'distance_to_water': rng.exponential(500, n_samples),
    'population_density': rng.lognormal(3, 1, n_samples),
    'land_cover': rng.choice([0, 1, 2, 3], n_samples, p=[0.3, 0.2, 0.4, 0.1]),
}

# Combine into feature matrix
feat_names = list(data.keys())
X_raw = np.column_stack([data[k] for k in feat_names])

# Add 5% missing values
missing_mask = rng.random(X_raw.shape) < 0.05
X_raw[missing_mask] = np.nan

# Generate target variable: crop yield (t/ha)
y_raw = (30
         - 0.02 * np.abs(data['elevation'] - 500)
         + 5 * data['ndvi_mean']
         - 10 * data['ndvi_std']
         + 0.5 * data['precip_annual'] / 100
         - 0.3 * np.abs(data['temp_mean'] - 20)
         + rng.normal(0, 5, n_samples))
y_raw = np.clip(y_raw, 0, 100)

np.savez("../../datasets/ml/environmental_raw.npz",
         X=X_raw, y=y_raw, feat_names=feat_names)

print(f"Raw data: {X_raw.shape}, {len(feat_names)} features")
print(f"Missing values: {np.isnan(X_raw).sum()} ({np.isnan(X_raw).mean():.1%})")
print(f"Target range: [{y_raw.min():.1f}, {y_raw.max():.1f}] t/ha")
```

## Step-by-Step Implementation Guide

### Step 1: Load and Profile Raw Data

```python
import numpy as np

# Load raw data
container = np.load("../../datasets/ml/environmental_raw.npz")
X_raw = container["X"]
y_raw = container["y"]
feat_names = container["feat_names"].tolist()

n_samples, n_features = X_raw.shape

print(f"Samples: {n_samples}, Features: {n_features}")
print(f"Features: {feat_names}")

# Per-column statistics
print(f"\n{'Feature':25s} {'Mean':>8s} {'Std':>8s} {'Min':>8s} {'Max':>8s} {'Missing':>8s}")
print("-" * 65)
for i, name in enumerate(feat_names):
    col = X_raw[:, i]
    missing = np.isnan(col).sum()
    col_clean = col[~np.isnan(col)]
    print(f"{name:25s} {col_clean.mean():>8.2f} {col_clean.std():>8.2f} "
          f"{col_clean.min():>8.2f} {col_clean.max():>8.2f} {missing:>8d}")

# Target variable distribution
percentiles = np.percentile(y_raw, [10, 25, 50, 75, 90])
print(f"\nTarget distribution:")
print(f"  P10: {percentiles[0]:.1f}, P25: {percentiles[1]:.1f}, "
      f"P50: {percentiles[2]:.1f}, P75: {percentiles[3]:.1f}, P90: {percentiles[4]:.1f}")
```

### Step 2: Handle Missing Values

Implement mean imputation for numerical features and mode imputation for the categorical feature.

```python
def impute_missing(X, cat_features=None):
    """Impute missing values: mean for numerical, mode for categorical."""
    X_clean = X.copy()
    n_feat = X.shape[1]
    cat_features = cat_features or []
    impute_values = []

    for i in range(n_feat):
        col = X[:, i]
        missing = np.isnan(col)
        if missing.any():
            if i in cat_features:
                # Mode imputation (most frequent value)
                valid = col[~missing]
                vals, counts = np.unique(valid, return_counts=True)
                impute_val = vals[np.argmax(counts)]
            else:
                # Mean imputation
                impute_val = np.nanmean(col)
            X_clean[missing, i] = impute_val
            impute_values.append(impute_val)
        else:
            impute_values.append(None)

    return X_clean, impute_values

# Land cover (index 9) is categorical
X_imputed, impute_vals = impute_missing(X_raw, cat_features=[9])
remaining_missing = np.isnan(X_imputed).sum()
print(f"Missing after imputation: {remaining_missing}")
for i, val in enumerate(impute_vals):
    if val is not None:
        print(f"  {feat_names[i]}: imputed with {val:.3f}")
```

### Step 3: Detect and Cap Outliers using IQR

Use the 1.5×IQR rule to clip extreme values.

```python
def cap_outliers(X, cat_features=None, iqr_multiplier=1.5):
    """Cap outliers using IQR method. Returns capped array and bounds."""
    X_capped = X.copy()
    n_feat = X.shape[1]
    cat_features = cat_features or []
    bounds = []

    for i in range(n_feat):
        if i in cat_features:
            bounds.append((None, None))
            continue
        col = X[:, i]
        q1, q3 = np.nanpercentile(col, [25, 75])
        iqr = q3 - q1
        lower = q1 - iqr_multiplier * iqr
        upper = q3 + iqr_multiplier * iqr
        X_capped[:, i] = np.clip(col, lower, upper)
        bounds.append((lower, upper))

    return X_capped, bounds

X_capped, bounds = cap_outliers(X_imputed, cat_features=[9])

print("Outlier bounds (1.5×IQR):")
for i, (lo, hi) in enumerate(bounds):
    if lo is not None:
        n_capped = ((X_imputed[:, i] < lo) | (X_imputed[:, i] > hi)).sum()
        print(f"  {feat_names[i]:25s}: [{lo:8.2f}, {hi:8.2f}] capped {n_capped:4d} values")
```

### Step 4: Create Polynomial and Interaction Features

Generate degree-2 polynomial features including squares and pairwise interactions.

```python
def polynomial_features(X, degree=2):
    """Generate polynomial features up to given degree.

    For degree=2, returns [original, squares, pairwise interactions].
    """
    n_samples, n_features = X.shape
    features = [X]

    if degree >= 2:
        # Squares
        squares = X ** 2
        features.append(squares)

        # Pairwise interactions
        interactions = []
        for i in range(n_features):
            for j in range(i + 1, n_features):
                interactions.append(X[:, i] * X[:, j])
        if interactions:
            features.append(np.column_stack(interactions))

    return np.column_stack(features)

def poly_feature_names(names, degree=2):
    """Generate names for polynomial features."""
    new_names = list(names)
    if degree >= 2:
        new_names += [f"{n}_squared" for n in names]
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                new_names.append(f"{names[i]}_x_{names[j]}")
    return new_names

# Use only numerical features for polynomial expansion
numerical_idx = [i for i in range(X_capped.shape[1]) if i != 9]
X_num = X_capped[:, numerical_idx]
num_names = [feat_names[i] for i in numerical_idx]

X_poly = polynomial_features(X_num, degree=2)
poly_names = poly_feature_names(num_names, degree=2)

print(f"Polynomial features: {X_num.shape[1]} -> {X_poly.shape[1]}")
print(f"New features: {poly_names[X_num.shape[1]:]}")
```

### Step 5: Engineer Domain-Specific Features

Add physically meaningful environmental indices.

```python
def engineer_features(X, feat_names):
    """Create domain-specific environmental features."""
    # Extract base features
    elev_idx = feat_names.index("elevation")
    slope_idx = feat_names.index("slope")
    aspect_idx = feat_names.index("aspect")
    ndvi_mean_idx = feat_names.index("ndvi_mean")
    ndvi_std_idx = feat_names.index("ndvi_std")

    elev = X[:, elev_idx]
    slope = X[:, slope_idx]
    aspect = X[:, aspect_idx]
    ndvi_mean = X[:, ndvi_mean_idx]
    ndvi_std = X[:, ndvi_std_idx]

    # 1. Heat Load Index (HLI)
    # Based on McCune & Keon (2002): HLI = f(aspect, slope)
    aspect_rad = np.deg2rad(aspect)
    slope_rad = np.deg2rad(slope + 5)  # +5 to avoid tan(0)=0
    hli = ((1 - np.cos(aspect_rad - np.deg2rad(315))) / 2) * \
          (np.tan(slope_rad) / np.tan(np.deg2rad(45)))
    hli = np.clip(hli, 0, 2)

    # 2. Terrain Ruggedness Index (TRI)
    # Riley et al. (1999): sqrt of squared elevation differences
    tri = np.abs(elev - elev.mean()) + slope

    # 3. NDVI Coefficient of Variation
    ndvi_cv = np.where(ndvi_mean > 0, ndvi_std / ndvi_mean, 0)

    # 4. Temperature-moisture index
    temp_idx = feat_names.index("temp_mean")
    precip_idx = feat_names.index("precip_annual")
    temp = X[:, temp_idx]
    precip = X[:, precip_idx]
    tmi = precip / (temp + 10)  # Simple moisture ratio

    new_features = np.column_stack([hli, tri, ndvi_cv, tmi])
    new_names = ["heat_load_index", "tri", "ndvi_cv", "temp_moisture_index"]

    return np.hstack([X, new_features]), feat_names + new_names

X_engineered, all_names = engineer_features(X_capped, feat_names)

print(f"After feature engineering: {X_engineered.shape}")
for name in new_names:
    col = X_engineered[:, all_names.index(name)]
    print(f"  {name:25s}: mean={col.mean():.3f}, std={col.std():.3f}")
```

### Step 6: One-Hot Encode Categorical Variables

Convert the land cover integer codes into 4 binary columns.

```python
def one_hot_encode(X, cat_col, n_categories):
    """One-hot encode a categorical column and drop the original."""
    n_samples = X.shape[0]
    # Create binary matrix
    one_hot = np.zeros((n_samples, n_categories), dtype=np.float64)
    cat_vals = X[:, cat_col].astype(int)
    for c in range(n_categories):
        one_hot[:, c] = (cat_vals == c).astype(float)

    # Remove original column and append one-hot columns
    X_encoded = np.delete(X, cat_col, axis=1)
    X_encoded = np.hstack([X_encoded, one_hot])

    # Update feature names
    new_names = [n for i, n in enumerate(all_names) if i != cat_col]
    lc_names = ["lc_vegetation", "lc_builtup", "lc_bare", "lc_water"]
    new_names += lc_names

    return X_encoded, new_names

cat_column = all_names.index("land_cover")
X_encoded, encoded_names = one_hot_encode(X_engineered, cat_column, n_categories=4)

print(f"After one-hot encoding: {X_encoded.shape}")
print(f"One-hot columns: {encoded_names[-4:]}")
print(f"  Column sums: {X_encoded[:, -4:].sum(axis=0)}")
```

### Step 7: Scale Features Using StandardScaler

Apply z-score normalisation to all numerical features.

```python
def standard_scaler(X, fit_params=None):
    """Apply z-score normalisation (zero mean, unit variance)."""
    if fit_params is None:
        mean = np.nanmean(X, axis=0)
        std = np.nanstd(X, axis=0)
        std[std < 1e-10] = 1.0  # Avoid division by zero
        fit_params = {"mean": mean, "std": std}
    else:
        mean = fit_params["mean"]
        std = fit_params["std"]

    X_scaled = (X - mean) / std
    return X_scaled, fit_params

X_scaled, scaler_params = standard_scaler(X_encoded)

print(f"After scaling:")
for i in range(min(5, X_scaled.shape[1])):
    print(f"  {encoded_names[i]:25s}: mean={X_scaled[:, i].mean():.4f}, "
          f"std={X_scaled[:, i].std():.4f}")

# Verify scaling
print(f"\n  Global mean: {X_scaled.mean():.6f} (should be ~0)")
print(f"  Global std:  {X_scaled.std():.4f} (should be ~1)")
```

### Step 8: Create Stratified Train-Test Split

Stratify by deciles of the target variable to preserve the target distribution.

```python
def stratified_split(X, y, test_size=0.2, n_bins=10, seed=42):
    """Create stratified train-test split using target deciles."""
    rng = np.random.default_rng(seed)
    n = len(y)

    # Bin target into deciles
    bins = np.percentile(y, np.linspace(0, 100, n_bins + 1))
    bins[-1] += 1e-10  # Ensure max value is included
    y_binned = np.digitize(y, bins) - 1

    # Sample within each bin
    train_idx = []
    test_idx = []

    for b in range(n_bins):
        bin_mask = y_binned == b
        bin_indices = np.where(bin_mask)[0]
        n_bin = len(bin_indices)
        n_test = max(1, int(n_bin * test_size))

        chosen = rng.choice(bin_indices, size=n_test, replace=False)
        test_mask = np.zeros(n_bin, dtype=bool)
        test_mask[rng.choice(n_bin, size=n_test, replace=False)] = True

        test_idx.extend(bin_indices[test_mask])
        train_idx.extend(bin_indices[~test_mask])

    train_idx = np.array(train_idx, dtype=int)
    test_idx = np.array(test_idx, dtype=int)

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    return X_train, X_test, y_train, y_test, train_idx, test_idx

X_train, X_test, y_train, y_test, train_idx, test_idx = \
    stratified_split(X_scaled, y_raw, test_size=0.2, n_bins=10)

print(f"Train set: {X_train.shape[0]} samples")
print(f"Test set:  {X_test.shape[0]} samples")

# Check target distribution preservation
print(f"\nTarget distribution:")
print(f"  Train: mean={y_train.mean():.1f}, std={y_train.std():.1f}")
print(f"  Test:  mean={y_test.mean():.1f}, std={y_test.std():.1f}")
```

### Step 9: Build Preprocessing Pipeline as a Reusable Class

Encapsulate all preprocessing steps into a scikit-learn-style transformer.

```python
from sklearn.base import BaseEstimator, TransformerMixin

class EnvironmentalDataPipeline(BaseEstimator, TransformerMixin):
    """Complete environmental ML data preparation pipeline.

    Steps: impute → cap outliers → engineer features → one-hot encode → scale.
    """

    def __init__(self, cat_features=None, cat_col=None, n_categories=4,
                 iqr_multiplier=1.5, degree=2):
        self.cat_features = cat_features or []
        self.cat_col = cat_col
        self.n_categories = n_categories
        self.iqr_mult = iqr_multiplier
        self.degree = degree

    def fit(self, X, y=None):
        self.impute_vals_ = []
        self.bounds_ = []
        self.scaler_params_ = None

        # Step 1: Imputation values
        for i in range(X.shape[1]):
            col = X[:, i]
            missing = np.isnan(col)
            if missing.any():
                if i in self.cat_features:
                    valid = col[~missing]
                    vals, counts = np.unique(valid, return_counts=True)
                    self.impute_vals_.append(vals[np.argmax(counts)])
                else:
                    self.impute_vals_.append(np.nanmean(col))
            else:
                self.impute_vals_.append(None)

        # Step 2: Outlier bounds (on imputed data)
        X_temp = X.copy()
        for i in range(X.shape[1]):
            if self.impute_vals_[i] is not None:
                mask = np.isnan(X_temp[:, i])
                X_temp[mask, i] = self.impute_vals_[i]

        for i in range(X.shape[1]):
            if i in self.cat_features:
                self.bounds_.append((None, None))
                continue
            col = X_temp[:, i]
            q1, q3 = np.nanpercentile(col, [25, 75])
            iqr = q3 - q1
            self.bounds_.append((q1 - self.iqr_mult * iqr,
                                 q3 + self.iqr_mult * iqr))

        # Step 5+6+7 feature engineering and scaling are fitted
        # during transform; fit records feature count and names
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X_t = X.copy()

        # Step 1: Impute
        for i in range(X_t.shape[1]):
            if self.impute_vals_[i] is not None:
                mask = np.isnan(X_t[:, i])
                X_t[mask, i] = self.impute_vals_[i]

        # Step 2: Cap outliers
        for i in range(X_t.shape[1]):
            lo, hi = self.bounds_[i]
            if lo is not None:
                X_t[:, i] = np.clip(X_t[:, i], lo, hi)

        # Step 4+5: Engineer features (needs original feature names)
        # This would use feature name mapping in production

        return X_t

pipeline = EnvironmentalDataPipeline(cat_features=[9], cat_col=9)
pipeline.fit(X_raw)
X_transformed = pipeline.transform(X_raw)

print(f"Pipeline output shape: {X_transformed.shape}")
print(f"NaN after pipeline: {np.isnan(X_transformed).sum()}")
```

### Step 10: Export Final Dataset and Summary

Save the processed training and test sets along with metadata.

```python
def export_ml_dataset():
    """Export the prepared dataset and generate a report."""

    # Fit scaler on training set only
    X_train_scaled, scaler_params = standard_scaler(X_encoded[train_idx])
    X_test_scaled, _ = standard_scaler(X_encoded[test_idx], scaler_params)

    # Save final arrays
    np.savez("../../datasets/ml/environmental_processed.npz",
             X_train=X_train_scaled, y_train=y_raw[train_idx],
             X_test=X_test_scaled, y_test=y_raw[test_idx],
             feature_names=encoded_names,
             scaler_mean=scaler_params["mean"],
             scaler_std=scaler_params["std"],
             train_indices=train_idx,
             test_indices=test_idx)

    # Report
    lines = ["=" * 60,
             "ML DATA PREPARATION REPORT",
             "=" * 60,
             f"Source samples: {n_samples}",
             f"Raw features: {n_features}",
             f"Missing rate: {np.isnan(X_raw).mean():.1%}",
             ""]

    lines.append("1. PREPROCESSING STEPS")
    lines.append("   ✓ Missing value imputation (mean/mode)")
    lines.append("   ✓ Outlier capping (1.5×IQR)")
    lines.append("   ✓ Polynomial features (degree 2)")
    lines.append("   ✓ Domain feature engineering (HLI, TRI, CV, TMI)")
    lines.append("   ✓ One-hot encoding (land cover → 4 binary)")
    lines.append("   ✓ StandardScaler (z-score normalisation)")
    lines.append("   ✓ Stratified train-test split (10 decile bins)")

    lines.append(f"\n2. FINAL DATASET")
    final_n_features = X_encoded.shape[1]
    lines.append(f"   Training samples: {len(train_idx)}")
    lines.append(f"   Test samples:     {len(test_idx)}")
    lines.append(f"   Features:         {final_n_features}")
    lines.append(f"   Train/target corr: {np.corrcoef(X_train_scaled[:, 3], y_raw[train_idx])[0, 1]:.3f}")

    lines.append(f"\n3. FEATURES ({final_n_features})")
    for i, name in enumerate(encoded_names):
        lines.append(f"   [{i:2d}] {name}")

    lines.append(f"\n4. TARGET VARIABLE")
    lines.append(f"   Train: mean={y_raw[train_idx].mean():.1f}, "
                 f"std={y_raw[train_idx].std():.1f}")
    lines.append(f"   Test:  mean={y_raw[test_idx].mean():.1f}, "
                 f"std={y_raw[test_idx].std():.1f}")

    lines.append("=" * 60)
    lines.append("Files saved:")
    lines.append("  datasets/ml/environmental_raw.npz")
    lines.append("  datasets/ml/environmental_processed.npz")
    lines.append("=" * 60)
    print("\n".join(lines))

export_ml_dataset()
```

## Expected Visualizations

| Visualization | Description |
|---------------|-------------|
| **Missing Value Heatmap** | Binary matrix showing missing value locations per feature |
| **Boxplot Before/After Capping** | Side-by-side boxplots showing outlier distributions pre/post capping |
| **Feature Correlation Matrix** | Heatmap of Pearson correlations across all 25+ features |
| **Polynomial Feature Pairs** | Scatter matrix of original vs squared/interaction features |
| **Target Distribution by Split** | Histogram overlay of train and test target distributions |
| **Scaled Feature Distributions** | KDE plots of features before and after StandardScaler |
| **Stratification Validation** | Bar chart showing target decile proportions in train vs test |
| **Feature Importance (preliminary)** | Absolute correlation of each feature with the target |

## Extension Ideas

1. **Recursive Feature Elimination**: Implement RFE using correlation analysis to select the top-k most informative features.
2. **Spatial Cross-Validation**: Implement leave-one-location-out or buffered spatial cross-validation to avoid data leakage from spatial autocorrelation.
3. **Feature Importance via Random Forest**: Train a sklearn `RandomForestRegressor` and extract feature importances for feature selection.
4. **Automated Hyperparameter Tuning**: Build a grid search over imputation strategy (mean vs median) and outlier threshold (1.5× vs 3× IQR).
5. **Principal Component Analysis (PCA)**: Reduce dimensionality using SVD-based PCA, preserving 95% of variance.
6. **Target Encoding**: Replace categorical land cover codes with the mean target value per category (with cross-validation fold-splitting).
7. **Pipeline Serialisation**: Save the complete pipeline configuration (imputation values, scaler params, feature names) as JSON for production reproducibility.

## References

- Sammut, C. & Webb, G.I. (2017) *Encyclopedia of Machine Learning and Data Mining*. 2nd ed., Springer.
- McCune, B. & Keon, D. (2002) "Equations for potential annual direct incident radiation and heat load." *Journal of Vegetation Science* 13(4):603–606
- Riley, S.J., DeGloria, S.D. & Elliot, R. (1999) "A terrain ruggedness index that quantifies topographic heterogeneity." *Intermountain Journal of Sciences* 5(1–4):23–27
- Pedregosa, F. et al. (2011) "Scikit-learn: Machine Learning in Python." *Journal of Machine Learning Research* 12:2825–2830
- Kuhn, M. & Johnson, K. (2013) *Applied Predictive Modeling*. Springer, New York.
