---
title: "Project 07 — Land Cover Classification Statistics"
---

# Project 07: Land Cover Classification Statistics

## Overview

Generate synthetic multispectral reference data, perform land cover classification using spectral index thresholding, compute accuracy statistics (confusion matrix, kappa, F1 scores), and produce area estimates with confidence intervals. Build a complete accuracy assessment workflow for land cover mapping.

```{admonition} Real-World Context
:class: note
Land cover classification is a cornerstone of remote sensing. Global products like ESA CCI Land Cover, MODIS Land Cover Type (MCD12Q1), and Copernicus Global Land Cover provide annual maps at 300m–500m resolution. Accuracy assessment using stratified random sampling and the F1 score (rather than overall accuracy alone) is now standard practice, especially for imbalanced classes.
```

## Learning Objectives

- Generate synthetic multispectral data with known land cover labels
- Compute spectral indices (NDVI, NDBI, NDWI) for discrimination
- Implement a rule-based classifier using index thresholds
- Compute a confusion matrix and derive overall accuracy, kappa, and per-class F1
- Estimate class areas with 95% confidence intervals using binomial proportions
- Analyze classification uncertainty through probability-based soft classification
- Apply a majority filter to smooth noise in the classified output

## Dataset Description

Synthetic Landsat-like 7-band multispectral scene (150×150 pixels) with 4 land cover classes: Vegetation, Built-up, Water, and Bare soil.

```python
import numpy as np

rng = np.random.default_rng(seed=42)

size = 150
n_classes = 4

# Ground truth labels
true_lc = rng.integers(0, n_classes, (size, size))

# Spectral signatures (green, red, NIR bands)
signatures = {
    0: {"green": 0.08, "red": 0.05, "nir": 0.40, "swir1": 0.12, "swir2": 0.06},  # Vegetation
    1: {"green": 0.16, "red": 0.18, "nir": 0.20, "swir1": 0.22, "swir2": 0.18},  # Built-up
    2: {"green": 0.04, "red": 0.02, "nir": 0.01, "swir1": 0.01, "swir2": 0.005}, # Water
    3: {"green": 0.12, "red": 0.10, "nir": 0.35, "swir1": 0.28, "swir2": 0.22},  # Bare soil
}

n_bands = 7
bands = np.zeros((n_bands, size, size))

for cls, sig in signatures.items():
    mask = true_lc == cls
    n_pix = mask.sum()
    bands[1][mask] = sig["green"] + rng.normal(0, 0.02, n_pix)
    bands[2][mask] = sig["red"]   + rng.normal(0, 0.02, n_pix)
    bands[3][mask] = sig["red"]   + rng.normal(0, 0.01, n_pix)
    bands[4][mask] = sig["nir"]   + rng.normal(0, 0.02, n_pix)
    bands[5][mask] = sig["swir1"] + rng.normal(0, 0.015, n_pix)
    bands[6][mask] = sig["swir2"] + rng.normal(0, 0.01, n_pix)

bands = np.clip(bands, 0, 1)

np.save("../../datasets/satellite/lc_multispectral.npy", bands)
np.save("../../datasets/satellite/lc_ground_truth.npy", true_lc)

print(f"Multispectral data: {bands.shape}")
print(f"Ground truth classes: {np.bincount(true_lc.ravel())}")
```

## Step-by-Step Implementation Guide

### Step 1: Load and Visualise Data

```python
import numpy as np

bands = np.load("../../datasets/satellite/lc_multispectral.npy")
true_lc = np.load("../../datasets/satellite/lc_ground_truth.npy")

n_bands, n_rows, n_cols = bands.shape
print(f"Bands: {n_bands}, Scene: {n_rows}x{n_cols}")

# Class distribution
classes, counts = np.unique(true_lc, return_counts=True)
class_names = ["Vegetation", "Built-up", "Water", "Bare soil"]
for c, cnt in zip(classes, counts):
    print(f"  {class_names[c]}: {cnt} pixels ({cnt / true_lc.size * 100:.1f}%)")

# Quick false-colour composite (NIR, Red, Green)
# Normalise each band to [0,1] for display
def stretch(band):
    p2, p98 = np.percentile(band, [2, 98])
    return np.clip((band - p2) / (p98 - p2 + 1e-10), 0, 1)

fc_composite = np.stack([stretch(bands[4]), stretch(bands[3]), stretch(bands[2])], axis=-1)
print(f"False-colour composite shape: {fc_composite.shape}")
```

### Step 2: Compute Spectral Indices

```python
# Extract bands
green, red, nir, swir1 = bands[1], bands[3], bands[4], bands[5]

# NDVI: Normalised Difference Vegetation Index
ndvi = np.where(nir + red > 0, (nir - red) / (nir + red), 0)

# NDBI: Normalised Difference Built-up Index
ndbi = np.where(swir1 + nir > 0, (swir1 - nir) / (swir1 + nir), 0)

# NDWI: Normalised Difference Water Index (McFeeters)
ndwi = np.where(green + nir > 0, (green - nir) / (green + nir), 0)

# MNDWI: Modified NDWI (Xu, 2006)
mndwi = np.where(green + swir1 > 0, (green - swir1) / (green + swir1), 0)

print(f"NDVI range: [{ndvi.min():.3f}, {ndvi.max():.3f}]")
print(f"NDBI range: [{ndbi.min():.3f}, {ndbi.max():.3f}]")
print(f"NDWI range: [{ndwi.min():.3f}, {ndwi.max():.3f}]")

# Mean indices per class
for cls in range(n_classes):
    mask = true_lc == cls
    print(f"  {class_names[cls]:12s} | NDVI={ndvi[mask].mean():.3f} "
          f"NDBI={ndbi[mask].mean():.3f} NDWI={ndwi[mask].mean():.3f}")
```

### Step 3: Define Classification Rule-Set

Build threshold-based decision rules using the spectral indices.

```python
def classify_rule_based(ndvi, ndbi, ndwi):
    """Classify pixels using index thresholds. Returns integer class map."""
    classified = np.full_like(ndvi, -1, dtype=np.int32)

    # Water: NDWI > 0.1 (or MNDWI > 0)
    classified[(ndwi > 0.1)] = 2

    # Vegetation: NDVI > 0.35 and not water
    classified[(ndvi > 0.35) & (classified == -1)] = 0

    # Bare soil: NDVI between 0.1 and 0.35, NDBI > -0.05
    classified[(ndvi > 0.1) & (ndvi <= 0.35) & (ndbi > -0.05) & (classified == -1)] = 3

    # Built-up: remaining pixels with NDBI > -0.1
    classified[(ndbi > -0.1) & (classified == -1)] = 1

    # Everything else defaults to bare soil
    classified[classified == -1] = 3

    return classified

classified = classify_rule_based(ndvi, ndbi, ndwi)

print(f"Classified distribution: {np.bincount(classified.ravel())}")
```

### Step 4: Generate Validation Sample

Create a random validation set (10% of pixels) ensuring all classes are represented.

```python
rng = np.random.default_rng(seed=123)

# Flatten arrays
true_flat = true_lc.ravel()
class_flat = classified.ravel()
n_pixels = len(true_flat)

# Random 10% sample
val_idx = rng.choice(n_pixels, size=int(0.1 * n_pixels), replace=False)

true_val = true_flat[val_idx]
pred_val = class_flat[val_idx]

print(f"Validation samples: {len(val_idx)}")
print(f"True distribution: {np.bincount(true_val)}")
print(f"Predicted distribution: {np.bincount(pred_val)}")
```

### Step 5: Compute Confusion Matrix

```python
def confusion_matrix(true, pred, n_classes):
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(true, pred):
        if 0 <= t < n_classes and 0 <= p < n_classes:
            cm[t, p] += 1
    return cm

cm = confusion_matrix(true_val, pred_val, n_classes)

print("Confusion Matrix:")
print("     |", " ".join(f"{class_names[j][:6]:>6s}" for j in range(n_classes)))
print("-" * (8 + 8 * n_classes))
for i in range(n_classes):
    row = " ".join(f"{cm[i, j]:6d}" for j in range(n_classes))
    print(f"{class_names[i][:6]:>4s} | {row}")
```

### Step 6: Calculate Accuracy Metrics

Compute overall accuracy, kappa coefficient, and per-class precision, recall, and F1.

```python
def accuracy_metrics(cm, class_names):
    n = len(class_names)
    overall = np.trace(cm) / cm.sum()

    # Per-class metrics
    precision = np.zeros(n)
    recall = np.zeros(n)
    f1 = np.zeros(n)
    for i in range(n):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        precision[i] = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall[i] = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1[i] = 2 * precision[i] * recall[i] / (precision[i] + recall[i] + 1e-10)

    # User's accuracy = precision, Producer's accuracy = recall
    print(f"\nOverall Accuracy: {overall:.2%}")
    print(f"Kappa: {compute_kappa(cm, n):.4f}")
    print(f"\n{'Class':15s} {'Precision':>10s} {'Recall':>10s} {'F1':>10s}")
    print("-" * 47)
    for i in range(n):
        print(f"{class_names[i]:15s} {precision[i]:10.2%} {recall[i]:10.2%} {f1[i]:10.2%}")
    return overall, precision, recall, f1

def compute_kappa(cm, n):
    total = cm.sum()
    p_obs = np.trace(cm) / total
    p_exp = sum(cm[i, :].sum() * cm[:, i].sum() for i in range(n)) / total ** 2
    return (p_obs - p_exp) / (1 - p_exp + 1e-10)

overall, precision, recall, f1 = accuracy_metrics(cm, class_names)
```

### Step 7: Class Area Estimation with Confidence Intervals

```python
# Area from classified map
pixel_area_km2 = 0.09  # 30m resolution -> 0.09 ha = 0.0009 km²
total_area_km2 = n_rows * n_cols * pixel_area_km2 / 100

print(f"\nClass Area Estimates (total scene: {total_area_km2:.2f} km²):")
print(f"{'Class':15s} {'Pixels':>8s} {'Area (km²)':>10s} {'95% CI':>18s}")
print("-" * 53)

for cls in range(n_classes):
    n_pix = (classified == cls).sum()
    area = n_pix * pixel_area_km2 / 100
    # Binomial proportion CI (Wilson score)
    p_hat = n_pix / classified.size
    z = 1.96
    denom = 1 + z**2 / classified.size
    p_adj = (p_hat + z**2 / (2 * classified.size)) / denom
    ci = z * np.sqrt(p_hat * (1 - p_hat) / classified.size + z**2 / (4 * classified.size**2)) / denom
    ci_area = ci * total_area_km2
    print(f"{class_names[cls]:15s} {n_pix:8d} {area:10.2f} ({area-ci_area*100:.2f}, {area+ci_area*100:.2f})")
```

### Step 8: Apply Majority Filter for Class Map Smoothing

Remove salt-and-pepper noise using a 3×3 majority filter.

```python
def majority_filter(class_map, kernel_size=3):
    """Apply a majority (modal) filter to smooth classification."""
    from scipy.ndimage import generic_filter

    def mode_func(x):
        vals, counts = np.unique(x, return_counts=True)
        return vals[np.argmax(counts)]

    return generic_filter(class_map, mode_func, size=kernel_size)

classified_smooth = majority_filter(classified, kernel_size=3)

# Compare before/after
changes = (classified != classified_smooth).sum()
print(f"Pixels changed by smoothing: {changes} ({changes / classified.size:.1%})")

# Recompute accuracy with smoothed map
class_flat_smooth = classified_smooth.ravel()
pred_val_smooth = class_flat_smooth[val_idx]
cm_smooth = confusion_matrix(true_val, pred_val_smooth, n_classes)
overall_smooth = np.trace(cm_smooth) / cm_smooth.sum()
print(f"Overall accuracy after smoothing: {overall_smooth:.2%} "
      f"(was {overall:.2%})")
```

### Step 9: Soft Classification and Uncertainty Mapping

Compute class membership probabilities from index distances for uncertainty analysis.

```python
def soft_classification(ndvi, ndwi):
    """Estimate class probabilities based on distance to index centroids."""
    # Reference centroids (from training data)
    centroids = {
        0: np.array([0.65, -0.05, -0.10]),   # Vegetation: high NDVI
        1: np.array([0.05, 0.12, -0.20]),     # Built-up: high NDBI
        2: np.array([-0.05, -0.15, 0.35]),    # Water: high NDWI
        3: np.array([0.20, 0.05, -0.15]),     # Bare soil: moderate
    }

    # Stack indices
    indices = np.stack([ndvi, ndbi, ndwi], axis=-1)
    n_classes = len(centroids)
    h, w = ndvi.shape
    probs = np.zeros((h, w, n_classes))

    for cls, centroid in centroids.items():
        dist = np.sqrt(((indices - centroid) ** 2).sum(axis=-1))
        probs[:, :, cls] = np.exp(-dist / 0.15)

    # Normalise to sum to 1
    probs = probs / probs.sum(axis=-1, keepdims=True)

    # Uncertainty: 1 - max probability
    max_prob = probs.max(axis=-1)
    uncertainty = 1 - max_prob

    print(f"Uncertainty range: [{uncertainty.min():.3f}, {uncertainty.max():.3f}]")
    print(f"High uncertainty (>0.5): {(uncertainty > 0.5).mean() * 100:.1f}%")
    return probs, uncertainty

probs, uncertainty = soft_classification(ndvi, ndwi)
```

### Step 10: Export Classification Report

```python
def export_classification_report():
    lines = ["=" * 60,
             "LAND COVER CLASSIFICATION REPORT",
             "=" * 60,
             f"Scene dimensions: {n_rows}x{n_cols} pixels",
             f"Pixel resolution: 30 m",
             f"Number of classes: {n_classes}",
             ""]

    lines.append("1. CLASSIFICATION RULES")
    lines.append("   Water:      NDWI > 0.1")
    lines.append("   Vegetation: NDVI > 0.35")
    lines.append("   Bare soil:  0.1 < NDVI <= 0.35 and NDBI > -0.05")
    lines.append("   Built-up:   NDBI > -0.1 (remaining)")

    lines.append(f"\n2. ACCURACY ASSESSMENT")
    lines.append(f"   Overall accuracy: {overall:.2%}")
    lines.append(f"   Kappa coefficient: {compute_kappa(cm, n_classes):.4f}")
    lines.append(f"   Validation samples: {len(val_idx)}")
    lines.append(f"\n   {'Class':15s}  {'F1 Score':>9s}")
    lines.append(f"   {'-'*26}")
    for i in range(n_classes):
        lines.append(f"   {class_names[i]:15s}  {f1[i]:9.2%}")

    lines.append(f"\n3. AREA ESTIMATES")
    lines.append(f"   Total area: {total_area_km2:.2f} km²")
    for cls in range(n_classes):
        n_pix = (classified == cls).sum()
        area = n_pix * pixel_area_km2 / 100
        pct = n_pix / classified.size * 100
        lines.append(f"   {class_names[cls]:15s}: {area:8.2f} km²  ({pct:.1f}%)")

    lines.append(f"\n4. UNCERTAINTY ANALYSIS")
    lines.append(f"   Mean uncertainty: {uncertainty.mean():.3f}")
    lines.append(f"   High uncertainty areas: {(uncertainty > 0.5).mean() * 100:.1f}%")

    lines.append(f"\n5. SMOOTHING IMPACT")
    lines.append(f"   Pixels changed by majority filter: {changes}")
    lines.append(f"   Accuracy before: {overall:.2%}, after: {overall_smooth:.2%}")

    lines.append("=" * 60)
    print("\n".join(lines))

export_classification_report()
```

## Expected Visualizations

| Visualization | Description |
|---------------|-------------|
| **False-Colour Composite** | NIR-red-green composite for visual interpretation |
| **Spectral Index Maps** | NDVI, NDBI, NDWI greyscale maps showing class separability |
| **Classified Map** | Thematic land cover map with 4 colours and legend |
| **Confusion Matrix Heatmap** | Colour-coded matrix of predicted vs true labels |
| **Accuracy Bar Chart** | Per-class precision, recall, and F1 scores side-by-side |
| **Smoothed Classification** | Majority-filtered class map with reduced salt-and-pepper |
| **Uncertainty Map** | Spatial distribution of classification uncertainty (red = uncertain) |
| **Class Area Pie Chart** | Proportional area of each land cover type with confidence bars |

## Extension Ideas

1. **Maximum Likelihood Classification**: Replace the rule-set with a Gaussian maximum likelihood classifier assuming normally distributed class densities.
2. **Stratified Random Sampling**: Implement stratified validation sampling that preserves class proportions rather than simple random sampling.
3. **Object-Based Image Analysis (OBIA)**: Segment the image using superpixels (SLIC or quickshift) and classify segments instead of individual pixels.
4. **Change Detection**: Classify two images from different time periods and compute a change matrix to identify LULCC transitions.
5. **Spectral Unmixing**: Estimate sub-pixel fractional abundances using linear spectral mixture analysis with endmembers.
6. **Ensemble Classification**: Combine multiple classifiers (rule-based, k-NN, random forest) using majority voting to improve accuracy.
7. **Accuracy Area Adjustment**: Apply the estimator recommended by Olofsson et al. (2014) for unbiased area estimation from stratified samples.

## References

- Congalton, R.G. & Green, K. (2019) *Assessing the Accuracy of Remotely Sensed Data: Principles and Practices*. 3rd ed., CRC Press.
- Olofsson, P. et al. (2014) "Good practices for estimating area and assessing accuracy of land change." *Remote Sensing of Environment* 148:42–57
- Foody, G.M. (2002) "Status of land cover classification accuracy assessment." *Remote Sensing of Environment* 80(1):185–201
- Xu, H. (2006) "Modification of normalised difference water index (NDWI) to enhance open water features." *International Journal of Remote Sensing* 27(14):3025–3033
- Zha, Y., Gao, J. & Ni, S. (2003) "Use of normalized difference built-up index in automatically mapping urban areas." *International Journal of Remote Sensing* 24(3):583–594
