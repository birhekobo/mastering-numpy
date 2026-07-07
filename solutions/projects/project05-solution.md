# Project 05: Satellite Image Processing — Solution

## Overview
Process a synthetic 7-band Landsat-like scene through radiometric calibration, band composites, spectral indices, image enhancement, PCA, and pan-sharpening.

## Complete Solution Code

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter, sobel

# Step 1: Load and Calibrate
dn = np.load("../../datasets/satellite/dn_scene.npy")
coeffs = np.load("../../datasets/satellite/calibration_coeffs.npy")
wavelengths = np.load("../../datasets/satellite/band_wavelengths.npy")
land_cover = np.load("../../datasets/satellite/land_cover.npy")

gain, offset = coeffs[:, 0], coeffs[:, 1]
reflectance = dn * gain[None, None, :] + offset[None, None, :]
n_rows, n_cols = dn.shape[0], dn.shape[1]

# Step 2: Band Composites
true_color = reflectance[:, :, [3, 2, 1]]
false_color = reflectance[:, :, [4, 3, 2]]
def gamma_correct(img, g=0.4): return np.clip(img**g, 0, 1)

# Step 3: Spectral Indices
nir, red, green, blue, swir2 = [reflectance[:, :, i] for i in [4, 3, 2, 1, 6]]
ndvi = (nir - red) / (nir + red + 1e-10)
ndwi = (green - nir) / (green + nir + 1e-10)
evi = 2.5 * (nir - red) / (nir + 6*red - 7.5*blue + 1)
nbr = (nir - swir2) / (nir + swir2 + 1e-10)
print(f"NDVI: [{ndvi.min():.3f}, {ndvi.max():.3f}], Mean: {ndvi.mean():.3f}")

# Step 4: Histogram Equalization
def histogram_equalize(band, n_bins=65536):
    hist, bins = np.histogram(band, bins=n_bins, range=(0, band.max()))
    cdf = (hist.cumsum() - hist.cumsum().min()) / (hist.cumsum().max() - hist.cumsum().min()) * band.max()
    return np.interp(band, bins[:-1], cdf)

nir_eq = histogram_equalize(nir)

# Step 5: Pan-Sharpening (Brovey Transform)
pan = reflectance[:, :, [1, 2, 3]].mean(axis=2)
ms_sum = true_color.mean(axis=2)
ratio = pan / (ms_sum + 1e-10)
sharpened = np.clip(true_color * ratio[:, :, None], 0, 1)

# Step 6: PCA
pixels = reflectance.reshape(-1, 7)
centered = pixels - pixels.mean(axis=0)
cov = centered.T @ centered / (pixels.shape[0] - 1)
eigvals, eigvecs = np.linalg.eigh(cov)
idx = np.argsort(eigvals)[::-1]
pca_scores = centered @ eigvecs[:, idx]
pc1_map = pca_scores[:, 0].reshape(n_rows, n_cols)
explained = eigvals[idx] / eigvals.sum()
print(f"PC1 explains {explained[0]*100:.1f}% of variance")

# Step 7: Visualization Dashboard
fig, axes = plt.subplots(3, 3, figsize=(16, 14))
axes[0,0].imshow(gamma_correct(true_color)); axes[0,0].set_title("True Color")
axes[0,1].imshow(gamma_correct(false_color)); axes[0,1].set_title("False Color")
im = axes[0,2].imshow(ndvi, cmap="RdYlGn", vmin=-0.5, vmax=1); plt.colorbar(im, ax=axes[0,2])
axes[0,2].set_title("NDVI")
im = axes[1,0].imshow(ndwi, cmap="Blues", vmin=-1, vmax=1); plt.colorbar(im, ax=axes[1,0])
axes[1,0].set_title("NDWI")
im = axes[1,1].imshow(evi, cmap="RdYlGn", vmin=-0.5, vmax=1); plt.colorbar(im, ax=axes[1,1])
axes[1,1].set_title("EVI")
edge_mag = np.sqrt(sobel(nir, axis=0)**2 + sobel(nir, axis=1)**2)
axes[1,2].imshow(edge_mag, cmap="gray"); axes[1,2].set_title("Edges (Sobel)")
axes[2,0].imshow(gamma_correct(sharpened)); axes[2,0].set_title("Pan-Sharpened")
scale = np.abs(pc1_map).max()
axes[2,1].imshow(pc1_map, cmap="RdBu_r", vmin=-scale, vmax=scale); axes[2,1].set_title("PC1")
from matplotlib.colors import ListedColormap
axes[2,2].imshow(land_cover, cmap=ListedColormap(["yellow","blue","red","green"]), vmin=0, vmax=3)
axes[2,2].set_title("Land Cover")
plt.tight_layout()
```

## Expected Outputs
- True-color and false-color composites with gamma correction
- NDVI clearly separating vegetation (high) from water (negative)
- PCA first component capturing dominant spatial variation

## Alternative Approaches
1. **Dark Object Subtraction (DOS)** for atmospheric correction
2. **Gram-Schmidt pan-sharpening** instead of Brovey
3. **Independent Component Analysis (ICA)** for noise separation
4. **Deep learning super-resolution** for spatial enhancement
