---
title: "Final Capstone Assessment"
---

# Final Capstone Assessment

**Comprehensive NumPy Project** | **Due: End of Week 15** | **Total Points: 100**

```{admonition} Overview
:class: info
The final capstone assessment integrates all skills developed throughout the course. You will select one of three project options, implement a complete NumPy-based analysis pipeline, and submit a polished deliverable package. This assesses your ability to apply NumPy to real-world problems independently.
```

---

## Certificate Criteria

```{admonition} Certificate Requirements
:class: warning
To receive a course certificate, you must achieve **80% or higher** on **all** of the following:
1. **Mid-Course Assessment** (≥ 80/100)
2. **Final Capstone Assessment** (≥ 80/100)
3. **Combined Quiz Average** (≥ 80% across all 15 module quizzes)
4. **At least 6 of 10 projects** submitted with passing scores

A **Certificate of Distinction** is awarded for ≥ 90% on all assessment components and ≥ 8 projects submitted with an A grade.
```

---

## Project Options (Choose One)

---

### Option A: Complete Climate Data Analysis Pipeline

**Domain:** Climatology / Earth Science

#### Description

Build a comprehensive climate data analysis pipeline that processes multi-decadal gridded temperature and precipitation data. The pipeline should compute climate normals, detect trends, identify extreme events, and produce a climate summary report.

#### Dataset

You are provided with synthetic NetCDF-like data (stored as `.npy` arrays):

| File | Shape | Description |
|------|-------|-------------|
| `tas_monthly.npy` | `(360, 64, 128)` | Monthly near-surface air temperature (°C), 30 years |
| `pr_monthly.npy` | `(360, 64, 128)` | Monthly precipitation (mm/month), 30 years |
| `lat.npy` | `(64,)` | Latitude values (degrees) |
| `lon.npy` | `(128,)` | Longitude values (degrees) |
| `land_mask.npy` | `(64, 128)` | Boolean: True for land grid cells |

#### Requirements

1. **Data Loading and Validation (10 pts)**
   - Load all arrays, check shapes and dtypes.
   - Handle any NaN or missing values appropriately.
   - Apply the land mask to focus on land-only analysis.

2. **Climate Normals (15 pts)**
   - Compute 30-year monthly climatologies (12 values for temperature and precipitation).
   - Compute seasonal means (DJF, MAM, JJA, SON).
   - Create anomaly arrays (monthly value minus climatological mean).

3. **Trend Analysis (20 pts)**
   - Compute spatially averaged temperature and precipitation time series.
   - Fit linear trends to annual means and map the trend per grid cell.
   - Use bootstrapping (Monte Carlo with 10,000 resamples) to estimate trend uncertainty.
   - Produce a map of significant trends ($p < 0.05$, after accounting for spatial autocorrelation).

4. **Extreme Event Detection (15 pts)**
   - Define a **heatwave** as ≥ 3 consecutive days exceeding the 90th percentile of the daily climatology.
   - Define a **drought** as ≥ 3 consecutive months with precipitation below the 20th percentile.
   - Count heatwave and drought events per decade and map their spatial distribution.

5. **Spatial Analysis (15 pts)**
   - Compute the correlation between annual temperature and precipitation at each grid cell.
   - Identify regions with temperature-precipitation coupling.
   - Compute the Empirical Orthogonal Functions (EOFs) of temperature anomalies using SVD.

6. **Report and Code Quality (25 pts)**
   - Well-organized Jupyter Notebook with Markdown cells explaining each step.
   - Modular Python functions with docstrings and type hints.
   - At least 6 publication-quality visualizations (time series, maps, EOF patterns).
   - A written summary of findings (≥ 500 words) discussing trends, extremes, and spatial patterns.

---

### Option B: Satellite Image Processing Chain

**Domain:** Remote Sensing / Image Processing

#### Description

Develop a satellite image processing pipeline that loads multi-spectral imagery (synthetic Landsat-like data), performs radiometric calibration, computes spectral indices, applies image enhancement, and classifies land cover. The entire pipeline must use NumPy as the computational backbone.

#### Dataset

| File | Shape | Description |
|------|-------|-------------|
| `scene_bands.npy` | `(7, 1000, 1000)` | 7 spectral bands (Coastal, Blue, Green, Red, NIR, SWIR1, SWIR2) |
| `scene_metadata.npy` | `(7,)` | Central wavelengths for each band (nm) |
| `calibration_coeffs.npy` | `(7, 2)` | Gain and offset for radiometric calibration per band |
| `cloud_mask.npy` | `(1000, 1000)` | Boolean: True for cloud-contaminated pixels |
| `training_data.npy` | `(5000, 7)` | Spectral signatures for 5 land cover classes |
| `training_labels.npy` | `(5000,)` | Integer labels: 0=Water, 1=Forest, 2=Urban, 3=Agriculture, 4=Barren |

#### Requirements

1. **Radiometric Calibration (10 pts)**
   - Convert digital numbers (DN) to top-of-atmosphere (TOA) reflectance using gain/offset.
   - Clip values to valid range [0, 1] and rescale to [0, 10000] (integer scaling).
   - Apply the cloud mask to flag cloudy pixels as NaN.

2. **Spectral Indices (20 pts)**
   - Compute at least 5 indices using vectorized NumPy operations:

     $$ \text{NDVI} = \frac{\text{NIR} - \text{Red}}{\text{NIR} + \text{Red}} $$

     $$ \text{NDWI} = \frac{\text{Green} - \text{NIR}}{\text{Green} + \text{NIR}} $$

     $$ \text{NBR} = \frac{\text{NIR} - \text{SWIR2}}{\text{NIR} + \text{SWIR2}} $$

     $$ \text{EVI} = 2.5 \times \frac{\text{NIR} - \text{Red}}{\text{NIR} + 6 \times \text{Red} - 7.5 \times \text{Blue} + 1} $$

     $$ \text{SAVI} = \frac{\text{NIR} - \text{Red}}{\text{NIR} + \text{Red} + L} \times (1 + L), \quad L = 0.5 $$

   - Compute summary statistics (mean, std, percentiles) for each index over clear land pixels.

3. **Image Enhancement (15 pts)**
   - Apply histogram equalization to each band using `np.interp` and cumulative distribution functions.
   - Implement a simple linear contrast stretch (2%–98% saturation).
   - Create a true-color composite (Red=Band 4, Green=Band 3, Blue=Band 2) and a false-color composite (NIR, Red, Green).

4. **Land Cover Classification (20 pts)**
   - Compute the mean spectral signature for each class from training data.
   - Classify each scene pixel using **minimum Euclidean distance** to class means.
   - Implement a **3×3 majority filter** using `np.lib.stride_tricks.sliding_window_view` to smooth the classification.
   - Compute class area statistics (number of pixels and percentage of land area).

5. **Change Detection (15 pts)**
   - Given a second scene `scene2_bands.npy` from a different date, compute the difference in NDVI.
   - Identify pixels with NDVI change > ±0.3 and map gain/loss.
   - Compute a change matrix (class in scene 1 → class in scene 2).

6. **Report and Code Quality (20 pts)**
   - Complete Jupyter Notebook with modular, documented code.
   - At least 5 visualizations: true-color composite, false-color composite, classification map, NDVI map, change detection map.
   - Technical summary (≥ 400 words) describing methodology and results.

---

### Option C: ML Data Preparation and Modeling

**Domain:** Machine Learning / Data Science

#### Description

Build a comprehensive machine learning data preparation pipeline using only NumPy (no scikit-learn for the core implementation). Implement feature engineering, scaling, dimensionality reduction, and a from-scratch k-NN classifier. Compare your implementation with a reference scikit-learn model.

#### Dataset

| File | Shape | Description |
|------|-------|-------------|
| `raw_features.npy` | `(10000, 50)` | 50 raw features with mixed scales |
| `raw_targets.npy` | `(10000,)` | Binary classification labels (0/1) |
| `test_features.npy` | `(2000, 50)` | Held-out test set |
| `test_targets.npy` | `(2000,)` | Held-out test labels |
| `feature_names.npy` | `(50,)` | Names for each feature |
| `categorical_indices.npy` | `(10,)` | Indices of categorical features |
| `corrupted_indices.npy` | `(500,)` | Indices of rows with corrupted data in raw_features |

#### Requirements

1. **Data Cleaning and Imputation (10 pts)**
   - Identify and handle missing values (set to NaN) in `raw_features`.
   - Impute missing values using column-wise medians (for numerical) and mode (for categorical).
   - Detect outliers using the IQR method ($Q1 - 1.5 \times \text{IQR}$, $Q3 + 1.5 \times \text{IQR}$) and cap them.

2. **Feature Engineering (20 pts)**
   - Create polynomial features (degree 2) for the first 5 numerical features.
   - Create interaction terms (pairwise products) for features 0–4 with features 5–9.
   - One-hot encode the 10 categorical features.
   - Apply log transformation to right-skewed features (skewness > 2).
   - Bin 3 continuous features into quartiles using `np.digitize`.

3. **Feature Scaling and Dimensionality Reduction (15 pts)**
   - Standardize all numerical features to Z-scores ($z = (x - \mu) / \sigma$).
   - Implement min-max scaling as an alternative.
   - Perform PCA from scratch using SVD (`np.linalg.svd`) — compute eigenvalues, explained variance ratio, and project data onto top 10 principal components.
   - Plot the cumulative explained variance ratio and determine the minimum number of components to explain 95% variance.

4. **k-NN Classifier from Scratch (20 pts)**
   - Implement a k-NN classifier using **vectorized** NumPy (broadcasting for distance computation).
   - Support Euclidean, Manhattan, and cosine distance metrics.
   - Implement k-fold cross-validation (k=5) to select the optimal k (test k=1, 3, 5, 7, 9, 11, 15, 21).
   - Report accuracy, precision, recall, and F1-score on the held-out test set.

5. **Speed Comparison and Validation (15 pts)**
   - Compare your k-NN implementation with `sklearn.neighbors.KNeighborsClassifier` on speed and accuracy.
   - Use `%timeit` to benchmark both implementations on test data.
   - Discuss differences and why scikit-learn might be faster (C++ backend, KD-tree, etc.).

6. **Report and Code Quality (20 pts)**
   - Clean, well-documented Jupyter Notebook with clear sections.
   - All NumPy implementations should be vectorized (no Python loops over data points in distance computation).
   - At least 4 visualizations: explained variance plot, accuracy vs. k plot, confusion matrix, feature importance (from correlation analysis).
   - A written summary (≥ 500 words) comparing your implementation with scikit-learn, discussing challenges, and reflecting on the value of implementing ML algorithms from scratch.

---

## Submission Format

Submit a **single ZIP archive** containing:

```
capstone_project_yourname.zip
├── notebook.ipynb              # Main analysis notebook
├── src/
│   ├── __init__.py
│   ├── data_io.py               # Data loading functions
│   ├── processing.py            # Core processing functions
│   └── utils.py                 # Helper utilities
├── output/
│   ├── figures/                 # All generated figures (PNG, 300 DPI)
│   ├── results.npy              # Key numerical results
│   └── summary_report.md        # Written summary (in Markdown)
├── environment.yml              # Conda environment specification
└── README.md                    # Instructions to reproduce your work
```

```{admonition} Submission Requirements
:class: danger
- All code must be **reproducible** — the evaluator should be able to run your notebook end-to-end.
- Include clear comments and docstrings for all functions.
- Random seeds must be set for reproducibility (`np.random.default_rng(seed=42)`).
- Visualizations must have labeled axes, titles, legends, and colorbars where appropriate.
- Do **not** include large data files in your submission; assume they are available in `../../datasets/`.
```

---

## Evaluation Rubric

| Criterion | Weight | Excellent (90–100%) | Good (80–89%) | Satisfactory (70–79%) | Below Expectation (< 70%) |
|-----------|:------:|---------------------|---------------|----------------------|--------------------------|
| **Correctness** | 25% | All outputs correct, edge cases handled | Minor errors in edge cases | Some incorrect outputs | Major errors |
| **NumPy Best Practices** | 20% | Fully vectorized, no Python loops, optimal memory | Mostly vectorized, 1–2 loops | Several loops, suboptimal | Heavy looping, no vectorization |
| **Code Quality** | 15% | Modular, documented, follows PEP 8 | Well-organized, minor issues | Some documentation, inconsistent style | No documentation, messy |
| **Visualizations** | 15% | Publication-quality, informative, well-designed | Good, but some missing labels or legends | Basic plots, functional but plain | Missing or poor quality |
| **Analysis & Insights** | 15% | Deep insights, thorough discussion, statistical rigor | Good discussion, some insights | Surface-level analysis | No meaningful interpretation |
| **Reproducibility** | 10% | Fully reproducible, environment file, clear README | Reproducible with minor effort | Some steps manual | Cannot reproduce |

**Total: 100 points**

### Point Breakdown

| Component | Points |
|-----------|:------:|
| Data Loading & Validation | 10 |
| Core Analysis (Tasks 2–4) | 55 |
| Visualizations | 15 |
| Code Quality & Documentation | 10 |
| Written Summary | 10 |
| **Total** | **100** |

```{admonition} Late Submission Policy
:class: warning
- Submissions up to 24 hours late: −10% penalty
- Submissions 24–72 hours late: −25% penalty
- Submissions beyond 72 hours: not accepted without prior instructor approval
```

---

## References and Resources

- NumPy Documentation: https://numpy.org/doc/stable/
- Matplotlib Documentation: https://matplotlib.org/stable/
- scikit-learn Documentation: https://scikit-learn.org/stable/
- Course Modules 9–15 (Array Manipulation, Performance, Scientific Apps, ML, Visualization, Scientific Libraries)

```{admonition} Note
:class: tip
Review the submissions of Projects 1–10 for code patterns and approaches that may be useful in your capstone. The capstone expectations are higher — you should demonstrate **independent synthesis** of the skills learned, not just reuse project code verbatim.
```
