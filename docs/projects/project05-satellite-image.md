---
title: "Project 05 — Satellite Image Processing"
---

# Project 05: Satellite Image Processing

## Overview

Process a multi-spectral satellite image (simulating Landsat 8/9 OLI data) through a complete pipeline: radiometric calibration, band composites, spectral index computation, image enhancement, and pan-sharpening. This project demonstrates how NumPy is the computational foundation for remote sensing image processing.

```{admonition} Real-World Context
:class: note
Landsat 8/9, Sentinel-2, and MODIS are the most widely used Earth observation platforms. Each scene contains multiple spectral bands stored as 2D arrays. All processing — from atmospheric correction to classification — is fundamentally NumPy array manipulation.
```

## Learning Objectives

- Perform radiometric calibration (DN → reflectance) using vectorized operations
- Create true-color and false-color composites via band stacking
- Compute spectral indices (NDVI, NDWI, NBR, EVI) as ratio-based array operations
- Apply image enhancement techniques (histogram equalization, contrast stretching)
- Implement pan-sharpening using the Brovey transform

## Dataset Description

Synthetic 7-band Landsat-like scene (1000×1000 pixels) with realistic spectral characteristics for an urban-agricultural landscape.

```python
import numpy as np

rng = np.random.default_rng(seed=42)

n_rows, n_cols = 500, 500  # Smaller for demonstration
n_bands = 7

# Spectral band wavelengths (nm) for Landsat 8 OLI
wavelengths = np.array([443, 482, 561, 655, 865, 1610, 2200])
band_names = ["Coastal", "Blue", "Green", "Red", "NIR", "SWIR1", "SWIR2"]

# Generate spatial structure: agricultural fields, urban area, water, forest
X, Y = np.meshgrid(np.arange(n_cols), np.arange(n_rows))

# Land cover classes
land_cover = np.zeros((n_rows, n_cols), dtype=int)

# Water (large lake)
lake_mask = (X - 250)**2 / 150**2 + (Y - 200)**2 / 100**2 <= 1
land_cover[lake_mask] = 1

# Urban area (city center)
urban_mask = (X - 350)**2 / 80**2 + (Y - 350)**2 / 60**2 <= 1
land_cover[urban_mask & ~lake_mask] = 2

# Forest
forest_mask = (X - 80)**2 / 120**2 + (Y - 100)**2 / 90**2 <= 1
land_cover[forest_mask & ~lake_mask & ~urban_mask] = 3

# Agriculture (remaining area with field pattern)
agriculture_mask = ~lake_mask & ~urban_mask & ~forest_mask

# Synthetic spectral signatures (reflectance values per band)
signatures = {
    0: np.array([0.05, 0.06, 0.08, 0.10, 0.40, 0.35, 0.20]),   # Forest (high NIR)
    1: np.array([0.03, 0.04, 0.05, 0.02, 0.01, 0.01, 0.005]),  # Water (low all, especially NIR)
    2: np.array([0.10, 0.12, 0.15, 0.18, 0.25, 0.30, 0.28]),   # Urban (moderate, flat)
    3: np.array([0.06, 0.07, 0.09, 0.12, 0.45, 0.32, 0.18]),   # Agriculture (high NIR, lower SWIR)
}

# Generate multi-spectral image
scene = np.zeros((n_rows, n_cols, n_bands))
for cls, sig in signatures.items():
    mask = land_cover == cls if cls > 0 else agriculture_mask
    for b in range(n_bands):
        scene[mask, b] = sig[b] + rng.normal(0, 0.02, mask.sum())

# Add atmospheric haze (path radiance: higher in blue)
haze = np.array([0.05, 0.04, 0.03, 0.02, 0.01, 0.005, 0.003])
scene += haze[None, None, :]

# Add striping (sensor artifact)
for i in range(0, n_rows, 20):
    scene[i, :, :] *= 0.95

# Clip to valid reflectance [0, 1]
scene = np.clip(scene, 0, 1)

# Convert to 16-bit digital numbers (DN) simulating raw data
gain = np.array([0.0001, 0.0001, 0.0001, 0.0001, 0.0001, 0.0001, 0.0001])
offset = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
dn_scene = (scene / gain[None, None, :] + offset[None, None, :]).astype(np.uint16)

np.save("../../datasets/satellite/dn_scene.npy", dn_scene)
np.save("../../datasets/satellite/land_cover.npy", land_cover)
np.save("../../datasets/satellite/band_wavelengths.npy", wavelengths)
np.save("../../datasets/satellite/calibration_coeffs.npy",
        np.column_stack([gain, offset]))

print(f"DN scene: {dn_scene.shape}, dtype={dn_scene.dtype}")
print(f"DN range: [{dn_scene.min()}, {dn_scene.max()}]")
```

## Step-by-Step Implementation Guide

### Step 1: Load and Calibrate Data

```python
import numpy as np

dn = np.load("../../datasets/satellite/dn_scene.npy")
coeffs = np.load("../../datasets/satellite/calibration_coeffs.npy")
land_cover = np.load("../../datasets/satellite/land_cover.npy")
wavelengths = np.load("../../datasets/satellite/band_wavelengths.npy")

# Radiometric calibration: DN → TOA reflectance
gain = coeffs[:, 0]
offset = coeffs[:, 1]
reflectance = dn * gain[None, None, :] + offset[None, None, :]

print(f"Reflectance shape: {reflectance.shape}")
print(f"Reflectance range: [{reflectance.min():.4f}, {reflectance.max():.4f}]")

# Band-by-band statistics
for i, name in enumerate(["Coastal", "Blue", "Green", "Red", "NIR", "SWIR1", "SWIR2"]):
    band = reflectance[:, :, i]
    print(f"{name:8s} ({wavelengths[i]:.0f}nm): "
          f"mean={band.mean():.3f}, std={band.std():.3f}")
```

### Step 2: Create Band Composites

```python
# True-color composite: R=Red, G=Green, B=Blue
true_color = reflectance[:, :, [3, 2, 1]]  # Red, Green, Blue bands

# False-color (NIR) composite: R=NIR, G=Red, B=Green
false_color = reflectance[:, :, [4, 3, 2]]  # NIR, Red, Green

# Apply gamma correction for display (0.4 gamma)
def gamma_correct(img, gamma=0.4):
    return np.clip(img ** gamma, 0, 1)

true_color_display = gamma_correct(true_color)
false_color_display = gamma_correct(false_color)

print(f"True-color range: R[{true_color[:,:,0].min():.3f}, {true_color[:,:,0].max():.3f}]")
print(f"False-color range: R[NIR]={false_color[:,:,0].min():.3f}–{false_color[:,:,0].max():.3f}")
```

### Step 3: Compute Spectral Indices

Compute vegetation, water, and burn indices using vectorized NumPy.

```python
# Extract bands
coastal = reflectance[:, :, 0]
blue = reflectance[:, :, 1]
green = reflectance[:, :, 2]
red = reflectance[:, :, 3]
nir = reflectance[:, :, 4]
swir1 = reflectance[:, :, 5]
swir2 = reflectance[:, :, 6]

# NDVI: Normalized Difference Vegetation Index
ndvi = (nir - red) / (nir + red + 1e-10)

# NDWI: Normalized Difference Water Index
ndwi = (green - nir) / (green + nir + 1e-10)

# NBR: Normalized Burn Ratio
nbr = (nir - swir2) / (nir + swir2 + 1e-10)

# EVI: Enhanced Vegetation Index
evi = 2.5 * (nir - red) / (nir + 6 * red - 7.5 * blue + 1 + 1e-10)

# SAVI: Soil-Adjusted Vegetation Index
L = 0.5
savi = (nir - red) / (nir + red + L + 1e-10) * (1 + L)

indices = {"NDVI": ndvi, "NDWI": ndwi, "NBR": nbr, "EVI": evi, "SAVI": savi}
for name, idx in indices.items():
    print(f"{name}: [{idx.min():.3f}, {idx.max():.3f}], mean={idx.mean():.3f}")
```

### Step 4: Image Enhancement — Histogram Equalization

```python
def histogram_equalize(band, n_bins=65536):
    """Apply histogram equalization to a single band."""
    # Compute histogram and CDF
    hist, bins = np.histogram(band, bins=n_bins, range=(0, band.max()))
    cdf = hist.cumsum()
    cdf = (cdf - cdf.min()) / (cdf.max() - cdf.min()) * band.max()
    
    # Interpolate
    return np.interp(band, bins[:-1], cdf).astype(band.dtype)

def linear_contrast_stretch(band, saturate=2):
    """Linear contrast stretch saturating top/bottom percentage."""
    p_low, p_high = np.percentile(band, [saturate, 100 - saturate])
    stretched = (band - p_low) / (p_high - p_low)
    return np.clip(stretched, 0, 1)

# Apply enhancements
nir_eq = histogram_equalize(nir)
nir_stretched = linear_contrast_stretch(nir, saturate=2)

print(f"NIR original: [{nir.min():.3f}, {nir.max():.3f}]")
print(f"NIR equalized: [{nir_eq.min():.3f}, {nir_eq.max():.3f}]")
print(f"NIR stretched: [{nir_stretched.min():.3f}, {nir_stretched.max():.3f}]")
```

### Step 5: Image Filtering

Apply spatial filters for noise reduction and edge detection.

```python
from scipy.ndimage import uniform_filter, sobel

# Smoothing: 5×5 mean filter
nir_smooth = uniform_filter(nir, size=5)

# Edge detection: Sobel filter on NIR band
edges_x = sobel(nir, axis=1)
edges_y = sobel(nir, axis=0)
edge_magnitude = np.sqrt(edges_x**2 + edges_y**2)

print(f"Edge magnitude: [{edge_magnitude.min():.4f}, {edge_magnitude.max():.4f}]")
print(f"Pixels with strong edges (>{edge_magnitude.mean() + 2*edge_magnitude.std()}): "
      f"{(edge_magnitude > edge_magnitude.mean() + 2 * edge_magnitude.std()).sum()}")
```

### Step 6: Pan-Sharpening (Brovey Transform)

Simulate pan-sharpening to enhance spatial resolution.

```python
# Simulate a panchromatic band (average of visible)
pan = reflectance[:, :, [1, 2, 3]].mean(axis=2)

# Brovey transform
def brovey_pansharpen(ms_bands, pan, weights=None):
    """
    Brovey transform for pan-sharpening.
    
    Each multispectral band is multiplied by (pan / sum of weighted MS bands).
    """
    if weights is None:
        weights = np.ones(ms_bands.shape[2]) / ms_bands.shape[2]
    
    ms_sum = np.tensordot(ms_bands, weights, axes=(2, 0))
    ratio = pan / (ms_sum + 1e-10)
    
    sharpened = np.zeros_like(ms_bands)
    for b in range(ms_bands.shape[2]):
        sharpened[:, :, b] = ms_bands[:, :, b] * ratio
    
    return np.clip(sharpened, 0, 1)

# Apply to true-color
true_color_ms = reflectance[:, :, [3, 2, 1]]  # R, G, B
sharpened = brovey_pansharpen(true_color_ms, pan)

print(f"Pan range: [{pan.min():.3f}, {pan.max():.3f}]")
print(f"Sharpened range: [{sharpened.min():.3f}, {sharpened.max():.3f}]")
```

### Step 7: Principal Component Analysis

Apply PCA to the 7 bands for dimensionality reduction and noise removal.

```python
# Reshape to (N_pixels, 7)
n_pixels = n_rows * n_cols
pixels = reflectance.reshape(n_pixels, n_bands)

# Center the data
mean_vec = pixels.mean(axis=0)
centered = pixels - mean_vec

# Covariance matrix
cov = centered.T @ centered / (n_pixels - 1)

# Eigendecomposition
eigvals, eigvecs = np.linalg.eigh(cov)
# Sort in descending order
idx = np.argsort(eigvals)[::-1]
eigvals = eigvals[idx]
eigvecs = eigvecs[:, idx]

# Project onto PC space
pca_scores = centered @ eigvecs

# Explained variance ratio
explained_ratio = eigvals / eigvals.sum()
cumulative = explained_ratio.cumsum()

print("Explained variance ratio per PC:")
for i in range(n_bands):
    print(f"  PC{i+1}: {explained_ratio[i]:.4f} ({cumulative[i]*100:.1f}% cumulative)")

# Reshape PC1 back to spatial map
pc1_map = pca_scores[:, 0].reshape(n_rows, n_cols)
print(f"\nPC1 captures largest variance: dominant spatial pattern")
```

### Step 8: Load and Compare with Ground Truth

```python
# Compare NDVI values across land cover classes
class_names = ["Agriculture", "Water", "Urban", "Forest"]
print("\nMean NDVI by land cover class:")
for cls in range(4):
    mask = land_cover == cls if cls > 0 else (land_cover == 0)
    if mask.any():
        mean_ndvi = ndvi[mask].mean()
        std_ndvi = ndvi[mask].std()
        print(f"  {class_names[cls]:15s}: {mean_ndvi:.3f} ± {std_ndvi:.3f}")

# Confusion matrix placeholder (if we had classification)
# This would compare classified map with ground truth land_cover
```

### Step 9: Create Visualization Dashboard

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(3, 3, figsize=(16, 14))

# 1. True Color
axes[0, 0].imshow(true_color_display)
axes[0, 0].set_title("True Color Composite (RGB=432)")
axes[0, 0].axis("off")

# 2. False Color
axes[0, 1].imshow(false_color_display)
axes[0, 1].set_title("False Color Composite (RGB=543)")
axes[0, 1].axis("off")

# 3. NDVI
im = axes[0, 2].imshow(ndvi, cmap="RdYlGn", vmin=-0.5, vmax=1.0)
plt.colorbar(im, ax=axes[0, 2], shrink=0.8, label="NDVI")
axes[0, 2].set_title("NDVI")
axes[0, 2].axis("off")

# 4. NDWI
im = axes[1, 0].imshow(ndwi, cmap="Blues", vmin=-1, vmax=1)
plt.colorbar(im, ax=axes[1, 0], shrink=0.8, label="NDWI")
axes[1, 0].set_title("NDWI (Water Index)")
axes[1, 0].axis("off")

# 5. EVI
im = axes[1, 1].imshow(evi, cmap="RdYlGn", vmin=-0.5, vmax=1.0)
plt.colorbar(im, ax=axes[1, 1], shrink=0.8, label="EVI")
axes[1, 1].set_title("Enhanced Vegetation Index")
axes[1, 1].axis("off")

# 6. Edge Detection
axes[1, 2].imshow(edge_magnitude, cmap="gray")
axes[1, 2].set_title("Edge Detection (NIR Sobel)")
axes[1, 2].axis("off")

# 7. Pan-sharpened
axes[2, 0].imshow(np.clip(sharpened ** 0.4, 0, 1))
axes[2, 0].set_title("Pan-Sharpened (Brovey)")
axes[2, 0].axis("off")

# 8. PCA Component 1
scale = np.abs(pc1_map).max()
axes[2, 1].imshow(pc1_map, cmap="RdBu_r", vmin=-scale, vmax=scale)
axes[2, 1].set_title("PCA First Component")
axes[2, 1].axis("off")

# 9. Land Cover Ground Truth
cmap = plt.matplotlib.colors.ListedColormap(["yellow", "blue", "red", "green"])
axes[2, 2].imshow(land_cover, cmap=cmap, vmin=0, vmax=3)
axes[2, 2].set_title("Land Cover Reference")
axes[2, 2].axis("off")

plt.tight_layout()
plt.savefig("../../docs/images/project05_satellite_dashboard.png", dpi=150)
plt.show()
```

### Step 10: Batch Processing Workflow

Create a reusable processing pipeline class.

```python
class SatelliteProcessor:
    """A modular satellite image processing pipeline."""

    def __init__(self, dn_image, gain, offset, wavelengths=None):
        self.dn = dn_image
        self.gain = gain
        self.offset = offset
        self.wavelengths = wavelengths
        self.reflectance = None
        self.indices = {}

    def calibrate(self):
        self.reflectance = self.dn * self.gain[None, None, :] + self.offset[None, None, :]
        return self

    def compute_index(self, name, b1, b2, op="nd"):
        """Compute normalized difference or simple ratio index.
        
        Parameters
        ----------
        name : str
        b1, b2 : int, band indices
        op : "nd" (normalized difference) or "ratio"
        """
        a, b = self.reflectance[:, :, b1], self.reflectance[:, :, b2]
        if op == "nd":
            self.indices[name] = (a - b) / (a + b + 1e-10)
        else:
            self.indices[name] = a / (b + 1e-10)
        return self

    def extract_subset(self, row_start, row_end, col_start, col_end):
        """Extract a spatial subset of the scene."""
        sub = SatelliteProcessor(self.dn[row_start:row_end, col_start:col_end],
                                  self.gain, self.offset)
        sub.reflectance = self.reflectance[row_start:row_end, col_start:col_end]
        return sub

# Usage
processor = (SatelliteProcessor(dn, gain, offset, wavelengths)
             .calibrate()
             .compute_index("NDVI", 4, 3)
             .compute_index("NDWI", 2, 4)
             .compute_index("NBR", 4, 6))
print("Computed indices:", list(processor.indices.keys()))
```

## Expected Visualizations

| Visualization | Description |
|---------------|-------------|
| **True Color Composite** | Natural-looking RGB image (Bands 4,3,2) with gamma correction |
| **False Color Composite** | NIR-Red-Green showing vegetation in red tones |
| **NDVI Map** | Vegetation greenness index with diverging colormap |
| **NDWI Map** | Water index highlighting lakes and moist areas |
| **Edge Detection** | Sobel filter output showing field boundaries and urban edges |
| **Pan-Sharpened Image** | Enhanced spatial resolution using Brovey transform |
| **PCA Component 1** | First principal component showing dominant spatial variability |
| **Land Cover Reference** | Ground truth classification map |

## Extension Ideas

1. **Atmospheric Correction**: Implement DOS (Dark Object Subtraction) or 6S radiative transfer model.
2. **Super-Resolution**: Use bicubic interpolation (`scipy.ndimage.zoom`) to upscale bands.
3. **Change Detection**: Load a second scene from a different date and compute difference and ratio images.
4. **Object-Based Image Analysis**: Segment the image using superpixels (SLIC) and compute segment statistics.
5. **Machine Learning Classification**: Implement a pixel-based ML classifier (e.g., Random Forest) using scikit-learn.
6. **Thermal Band Processing**: Add a thermal infrared band (Band 10) for land surface temperature estimation.

## References

- Chander, G. et al. (2009) "Summary of current radiometric calibration coefficients for Landsat MSS, TM, ETM+, and EO-1 ALI sensors." *Remote Sensing of Environment* 113(5):893–903
- Rouse, J.W. et al. (1973) "Monitoring vegetation systems in the Great Plains with ERTS." *3rd ERTS Symposium*
- Gao, B.C. (1996) "NDWI — A normalized difference water index for remote sensing of vegetation liquid water." *Remote Sensing of Environment* 58(3):257–266
- Jensen, J.R. (2015) *Introductory Digital Image Processing: A Remote Sensing Perspective*, 4th ed., Pearson
