# Course Syllabus

## 📅 At a Glance

| Detail | Info |
|--------|------|
| **Duration** | 15 weeks (self-paced) |
| **Total Effort** | ~80–120 hours |
| **Modules** | 15 |
| **Projects** | 10 |
| **Quizzes** | 15 |
| **Assignments** | 5 |
| **Assessments** | Mid-course + Final capstone |
| **Difficulty** | 🟢 Beginner → 🟡 Intermediate → 🔴 Advanced |
| **Format** | Concept guides + Jupyter notebooks + exercises |

```{admonition} Time Estimates
:class: info
Each module is estimated at 5–8 hours for the average learner. Time varies based on prior experience. Exercises and quizzes add ~1–2 hours per module. Each project is scoped to 3–8 hours.
```

---

## 🧭 Course Map

```{admonition} Course Flow
:class: tip
**Phase 1 (Weeks 1–5)** — Foundations: array creation, indexing, reshaping, broadcasting, math operations.  
**Phase 2 (Weeks 6–10)** — Core techniques: statistics, linear algebra, random simulations, I/O, performance.  
**Phase 3 (Weeks 11–15)** — Applications: scientific computing, ML, visualization, ecosystem integration, capstone.
```

---

## 📚 Module Breakdown

---

### Phase 1 — Foundations

---

#### Module 1: Introduction to NumPy {#module-1}

| Detail | Value |
|--------|-------|
| **Week** | 1 |
| **Effort** | 5 hours |
| **Difficulty** | 🟢 Beginner |

**Description**

A gentle introduction to NumPy: what it is, why it matters, and your first encounter with the `ndarray`. Learn to install NumPy, create simple arrays, inspect their properties, and understand why vectorized operations are orders of magnitude faster than Python loops.

**Learning Objectives**

- [ ] Install and import NumPy (`import numpy as np`)
- [ ] Create 1D and 2D arrays from Python lists
- [ ] Use array attributes: `shape`, `dtype`, `ndim`, `size`, `itemsize`, `nbytes`
- [ ] Convert between Python lists and NumPy arrays
- [ ] Measure performance with `%timeit` to compare lists vs. arrays
- [ ] Understand the concept of vectorization at a high level

**Topics Covered**

- What is NumPy? History and ecosystem
- Installing NumPy
- The `ndarray` object
- Array attributes and inspection
- Vectorization vs. Python loops
- Performance benchmarking

**Math Foundations**

$ \text{Sum of squares} = \sum_{i=1}^{n} x_i^2 $

In NumPy: `np.sum(x ** 2)` vs. Python: `sum([xi**2 for xi in x])`

```python
import numpy as np

# Your first array
arr = np.array([[1, 2, 3], [4, 5, 6]])
print(f"Shape: {arr.shape}, Dtype: {arr.dtype}, Dims: {arr.ndim}")
```

**Exercises:** 8 problems | **Quiz:** 10 questions

---

#### Module 2: NumPy Arrays in Depth {#module-2}

| Detail | Value |
|--------|-------|
| **Week** | 2 |
| **Effort** | 6 hours |
| **Difficulty** | 🟢 Beginner |

**Description**

Dive deep into array creation techniques and data types. Master `np.zeros`, `np.ones`, `np.full`, `np.arange`, `np.linspace`, `np.eye`, and `np.random`. Understand memory layout (C-order vs. Fortran-order), and how `dtype` affects memory, performance, and precision.

**Learning Objectives**

- [ ] Create arrays with `np.zeros`, `np.ones`, `np.full`, `np.empty`, `np.eye`, `np.identity`
- [ ] Generate sequences with `np.arange` and `np.linspace`
- [ ] Specify and convert between dtypes: `int32`, `float64`, `complex128`, `bool`, etc.
- [ ] Understand C-contiguous (`C`) vs. Fortran-contiguous (`F`) memory layout
- [ ] Control precision: `float16`, `float32`, `float64`
- [ ] Create structured arrays with mixed dtypes

**Topics Covered**

- Built-in array creation functions
- Data types (`dtype`) in depth
- Memory layout and contiguity (`flags`)
- Structured arrays (`np.dtype`)
- Precision and performance trade-offs

**Math Foundations**

$ \text{Linspace: } x_i = a + \frac{i}{n-1}(b-a) \quad \text{for } i = 0, 1, \ldots, n-1 $

```python
# Data type precision example
import numpy as np
x32 = np.float32(0.1)
x64 = np.float64(0.1)
print(f"float32: {x32:.20f}\nfloat64: {x64:.20f}")
```

**Exercises:** 10 problems | **Quiz:** 10 questions | **Assignment 1** released

---

#### Module 3: Creating and Generating Arrays {#module-3}

| Detail | Value |
|--------|-------|
| **Week** | 3 |
| **Effort** | 5 hours |
| **Difficulty** | 🟢 Beginner |

**Description**

Advanced array creation: loading from files (`np.loadtxt`, `np.genfromtxt`, `np.load`), creating arrays with `np.fromfunction`, `np.fromiter`, `np.frombuffer`, and generating special matrices like Vandermonde and Toeplitz matrices.

**Learning Objectives**

- [ ] Load numerical data from text files with `np.loadtxt` and `np.genfromtxt`
- [ ] Create arrays from generators with `np.fromiter`
- [ ] Use `np.fromfunction` to create arrays from mathematical functions
- [ ] Create arrays from binary data with `np.frombuffer`
- [ ] Generate Vandermonde, tri-diagonal, and other special matrices

**Topics Covered**

- File-based array creation
- Generator-based creation
- Special matrix types
- Binary I/O basics

```python
# Loading real data
data = np.loadtxt("temperatures.csv", delimiter=",", skiprows=1)
print(f"Loaded {data.shape[0]} rows, {data.shape[1]} columns")
```

**Exercises:** 8 problems | **Quiz:** 10 questions

---

#### Module 4: Array Indexing and Slicing {#module-4}

| Detail | Value |
|--------|-------|
| **Week** | 4 |
| **Effort** | 7 hours |
| **Difficulty** | 🟡 Intermediate |

**Description**

Master all forms of array access: basic indexing, slicing with start:stop:step, advanced (fancy) indexing with integer arrays, Boolean masking, and `np.where`. Understand views vs. copies, and when modifications affect the original array.

**Learning Objectives**

- [ ] Index and slice 1D, 2D, and ND arrays with `start:stop:step`
- [ ] Use advanced indexing with integer arrays
- [ ] Create Boolean masks with comparison operators
- [ ] Use `np.where` for conditional selection
- [ ] Distinguish between views (memory-efficient) and copies
- [ ] Modify array elements using indexing and slicing

**Topics Covered**

- Basic indexing
- Slicing (`arr[2:10:2]`)
- Advanced (fancy) indexing
- Boolean indexing and masking
- Views vs. copies
- `np.where` and conditional logic

**Math Foundations**

$ \text{Boolean mask: } M_i = \begin{cases} \text{True} & \text{if } x_i > \mu \\ \text{False} & \text{otherwise} \end{cases} $

```python
# Boolean masking example
arr = np.random.randn(100)
mask = arr > 0
positive_values = arr[mask]
print(f"Mean of positives: {positive_values.mean():.3f}")
```

**Exercises:** 12 problems | **Quiz:** 10 questions | **Assignment 2** released

---

#### Module 5: Mathematical Operations {#module-5}

| Detail | Value |
|--------|-------|
| **Week** | 5 |
| **Effort** | 6 hours |
| **Difficulty** | 🟡 Intermediate |

**Description**

Universal functions (ufuncs), broadcasting, aggregation, and reduction operations. Understand how broadcasting works under the hood, master element-wise arithmetic, and learn the full suite of NumPy math functions.

**Learning Objectives**

- [ ] Use arithmetic ufuncs (`+`, `-`, `*`, `/`, `**`, `//`, `%`)
- [ ] Use trigonometric, exponential, logarithmic, and hyperbolic ufuncs
- [ ] Apply reduction operations: `sum`, `prod`, `min`, `max`, `cumsum`, `cumprod`
- [ ] Understand broadcasting rules and common pitfalls
- [ ] Create custom ufuncs with `np.frompyfunc`
- [ ] Use `np.einsum` for Einstein summation notation

**Topics Covered**

- Universal functions (ufuncs)
- Element-wise operations
- Broadcasting rules and examples
- Reduction and accumulation
- Custom ufuncs
- `np.einsum`

**Math Foundations**

$ \text{Broadcasting: } \mathbf{A}_{m \times n} + \mathbf{v}_{1 \times n} \rightarrow \mathbf{C}_{m \times n} $

$ \text{Matrix multiplication via einsum: } C_{ij} = \sum_k A_{ik} B_{kj} $

```python
# Broadcasting in action
a = np.array([[1, 2, 3], [4, 5, 6]])   # shape (2, 3)
b = np.array([10, 20, 30])              # shape (3,)
result = a + b                          # broadcasts to (2, 3)
print(result)
```

**Exercises:** 10 problems | **Quiz:** 10 questions | **Assignment 3** released

---

### Phase 2 — Core Techniques

---

#### Module 6: Statistics with NumPy {#module-6}

| Detail | Value |
|--------|-------|
| **Week** | 6 |
| **Effort** | 6 hours |
| **Difficulty** | 🟡 Intermediate |

**Description**

Comprehensive statistical functions: descriptive statistics, variance, covariance, correlation, percentiles, histograms, and binned statistics. Apply these to real-world datasets.

**Learning Objectives**

- [ ] Compute mean, median, mode, variance, standard deviation
- [ ] Calculate percentiles and quartiles with `np.percentile`
- [ ] Compute correlation coefficients with `np.corrcoef`
- [ ] Generate histograms with `np.histogram` and `np.histogram2d`
- [ ] Use `np.bincount` for frequency counts
- [ ] Perform binned statistics with `np.digitize` and `np.nanmean`

**Topics Covered**

- Descriptive statistics
- Variance and covariance
- Correlation
- Histograms and binned statistics
- Handling NaN values (`np.nanmean`, `np.nanstd`, etc.)

**Math Foundations**

$ \mu = \frac{1}{N} \sum_{i=1}^{N} x_i, \quad \sigma = \sqrt{\frac{1}{N} \sum_{i=1}^{N} (x_i - \mu)^2} $

$ r_{xy} = \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum (x_i - \bar{x})^2 \sum (y_i - \bar{y})^2}} $

```python
# Real-world statistics
temps = np.random.normal(loc=25, scale=5, size=1000)
print(f"Mean: {np.mean(temps):.1f}°C, Std: {np.std(temps):.1f}°C")
print(f"90th percentile: {np.percentile(temps, 90):.1f}°C")
```

**Exercises:** 10 problems | **Quiz:** 10 questions

---

#### Module 7: Linear Algebra {#module-7}

| Detail | Value |
|--------|-------|
| **Week** | 7 |
| **Effort** | 8 hours |
| **Difficulty** | 🔴 Advanced |

**Description**

A comprehensive tour of NumPy's linear algebra module (`np.linalg`). Vectors, matrices, dot products, matrix multiplication, inverses, determinants, eigenvalues and eigenvectors, SVD, solving linear systems, and matrix decompositions (LU, QR, Cholesky). Heavy emphasis on the mathematical formulation alongside the NumPy implementation.

**Learning Objectives**

- [ ] Compute dot products and matrix multiplication (`@` operator)
- [ ] Calculate matrix inverses with `np.linalg.inv`
- [ ] Compute determinants with `np.linalg.det`
- [ ] Solve linear systems with `np.linalg.solve`
- [ ] Compute eigenvalues and eigenvectors with `np.linalg.eig`
- [ ] Perform SVD with `np.linalg.svd`
- [ ] Understand LU, QR, and Cholesky decompositions
- [ ] Apply linear algebra to PCA and least-squares regression

**Topics Covered**

- Vector and matrix operations
- Matrix inverses and determinants
- Solving linear systems
- Eigenvalue decomposition
- Singular Value Decomposition (SVD)
- Matrix decompositions (LU, QR, Cholesky)
- Applications: PCA, least-squares, image compression

**Math Foundations**

$ \mathbf{A} \mathbf{x} = \mathbf{b} \quad \Rightarrow \quad \mathbf{x} = \mathbf{A}^{-1} \mathbf{b} $

$ \mathbf{A} = \mathbf{U} \boldsymbol{\Sigma} \mathbf{V}^T \quad \text{(SVD)} $

$ \text{PCA: } \mathbf{X} = \mathbf{U} \boldsymbol{\Sigma} \mathbf{V}^T, \quad \text{principal components} = \mathbf{V}^T $

```python
# Solving a linear system
A = np.array([[3, 1], [1, 2]])
b = np.array([9, 8])
x = np.linalg.solve(A, b)
print(f"Solution: x={x[0]:.2f}, y={x[1]:.2f}")
```

**Exercises:** 10 problems | **Quiz:** 10 questions | **Assignment 4** released

---

#### Module 8: Random Numbers and Simulation {#module-8}

| Detail | Value |
|--------|-------|
| **Week** | 8 |
| **Effort** | 7 hours |
| **Difficulty** | 🟡 Intermediate |

**Description**

Modern NumPy random number generation with `np.random.Generator`. Sample from probability distributions, control randomness with BitGenerators, and run Monte Carlo simulations for real-world problems.

**Learning Objectives**

- [ ] Use the modern `Generator` API (`rng = np.random.default_rng()`)
- [ ] Sample from continuous distributions: uniform, normal, exponential, beta, gamma
- [ ] Sample from discrete distributions: binomial, poisson, multinomial
- [ ] Control reproducibility with seedable `BitGenerators`
- [ ] Run Monte Carlo simulations for estimation and risk analysis
- [ ] Shuffle and permute arrays with `rng.shuffle` and `rng.permuted`

**Topics Covered**

- Random module architecture (`Generator` vs. legacy `RandomState`)
- BitGenerators: PCG64, Philox, SFC64
- Continuous distributions
- Discrete distributions
- Monte Carlo simulation
- Shuffling and permutation

**Math Foundations**

$ \text{Monte Carlo estimate: } \mathbb{E}[f(X)] \approx \frac{1}{N} \sum_{i=1}^{N} f(x_i), \quad x_i \sim P $

$ \text{Binomial distribution: } P(X = k) = \binom{n}{k} p^k (1-p)^{n-k} $

```python
# Monte Carlo estimation of π
rng = np.random.default_rng(seed=42)
N = 1_000_000
x = rng.uniform(-1, 1, N)
y = rng.uniform(-1, 1, N)
inside = (x**2 + y**2) <= 1
pi_estimate = 4 * inside.sum() / N
print(f"π ≈ {pi_estimate:.6f} (error: {abs(pi_estimate - np.pi):.6f})")
```

**Exercises:** 10 problems | **Quiz:** 10 questions

---

#### Module 9: Array Manipulation and I/O {#module-9}

| Detail | Value |
|--------|-------|
| **Week** | 9 |
| **Effort** | 6 hours |
| **Difficulty** | 🟡 Intermediate |

**Description**

Reshaping, transposing, concatenation, splitting, stacking, tiling, and repeating arrays. Reading and writing data in text, binary, and NumPy's native `.npy`/`.npz` formats. Working with structured arrays for mixed data types.

**Learning Objectives**

- [ ] Reshape, ravel, flatten, and transpose arrays
- [ ] Concatenate, stack, hstack, vstack, dstack arrays
- [ ] Split arrays with `np.split`, `np.hsplit`, `np.vsplit`
- [ ] Tile and repeat arrays
- [ ] Read/write CSV files with `np.loadtxt` and `np.savetxt`
- [ ] Save/load arrays with `np.save`, `np.load`, `np.savez`, `np.savez_compressed`
- [ ] Work with structured arrays (`dtype` with named fields)

**Topics Covered**

- Reshaping and reorganizing
- Combining arrays
- Splitting arrays
- Tiling and repeating
- Text file I/O
- Binary file I/O (`.npy`, `.npz`)
- Structured arrays

```python
# Saving and loading
arr = np.random.randn(100, 50)
np.save("my_array.npy", arr)
loaded = np.load("my_array.npy")
print(f"Loaded shape: {loaded.shape}")
```

**Exercises:** 10 problems | **Quiz:** 10 questions | **Assignment 5** released

---

#### Module 10: Performance Optimization {#module-10}

| Detail | Value |
|--------|-------|
| **Week** | 10 |
| **Effort** | 8 hours |
| **Difficulty** | 🔴 Advanced |

**Description**

Writing fast NumPy code. Profiling with `%timeit`, `line_profiler`, and `memory_profiler`. Vectorization strategies, memory layout optimization, in-place operations, using `numexpr`, and JIT compilation with Numba. Case studies comparing naive, vectorized, and JIT-accelerated implementations.

**Learning Objectives**

- [ ] Profile NumPy code for CPU and memory bottlenecks
- [ ] Optimize memory layout with contiguous arrays and `np.ascontiguousarray`
- [ ] Use in-place operations (`+=`, `*=`) to avoid copies
- [ ] Apply `numexpr` for multi-threaded expression evaluation
- [ ] Accelerate loops with Numba's `@njit` decorator
- [ ] Understand cache locality, striding, and vectorized instructions
- [ ] Choose between `np.einsum`, `@`, and `np.dot` for optimal matrix operations

**Topics Covered**

- Profiling techniques
- Vectorization strategies
- Memory layout and contiguity
- In-place operations
- `numexpr`
- Numba JIT compilation
- Case studies: image processing, simulation

```python
from numba import njit
import numpy as np

@njit
def black_scholes_monte_carlo(S, K, T, r, sigma, n_sims):
    """JIT-compiled Monte Carlo for European option pricing."""
    z = np.random.randn(n_sims)
    ST = S * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * z)
    return np.exp(-r * T) * np.maximum(ST - K, 0).mean()
```

**Exercises:** 10 problems | **Quiz:** 10 questions

---

### Phase 3 — Applications & Projects

---

#### Module 11: Scientific Applications {#module-11}

| Detail | Value |
|--------|-------|
| **Week** | 11 |
| **Effort** | 7 hours |
| **Difficulty** | 🔴 Advanced |

**Description**

Applying NumPy to scientific problems: solving ordinary differential equations (Euler, Runge-Kutta), numerical integration (trapezoidal, Simpson), fast Fourier transforms (FFT), convolution, correlation, image filtering, and signal processing basics.

**Learning Objectives**

- [ ] Solve ODEs with Euler and Runge-Kutta methods
- [ ] Perform numerical integration with `np.trapz` and `scipy.integrate`
- [ ] Compute FFT with `np.fft` and understand frequency-domain representation
- [ ] Apply convolution and correlation for signal/image filtering
- [ ] Implement basic image filters (Gaussian blur, Sobel edge detection)
- [ ] Process 2D arrays as images

**Topics Covered**

- ODE solving (Euler, RK4)
- Numerical integration (trapezoidal, Simpson)
- Fast Fourier Transform (FFT)
- Convolution and correlation
- Image filtering basics

**Math Foundations**

$ \text{RK4: } y_{n+1} = y_n + \frac{h}{6}(k_1 + 2k_2 + 2k_3 + k_4) $

$ \text{FFT: } \hat{f}_k = \sum_{n=0}^{N-1} f_n \cdot e^{-2\pi i k n / N} $

$ \text{Convolution: } (f * g)[n] = \sum_{m} f[m] g[n-m] $

```python
# FFT example: remove noise from a signal
t = np.linspace(0, 1, 1000)
signal = np.sin(2 * np.pi * 50 * t) + 0.5 * np.sin(2 * np.pi * 120 * t)
noisy = signal + 0.3 * np.random.randn(len(t))

freqs = np.fft.fftfreq(len(t), t[1] - t[0])
fft = np.fft.fft(noisy)
fft[np.abs(freqs) > 100] = 0  # low-pass filter
clean = np.fft.ifft(fft).real
```

**Exercises:** 8 problems | **Quiz:** 10 questions

---

#### Module 12: NumPy for Machine Learning {#module-12}

| Detail | Value |
|--------|-------|
| **Week** | 12 |
| **Effort** | 7 hours |
| **Difficulty** | 🔴 Advanced |

**Description**

Using NumPy as the backbone for machine learning workflows: data preprocessing, train/test splitting, standardization/normalization, one-hot encoding, distance computations, k-NN from scratch, linear regression via normal equation, gradient descent, and k-means clustering.

**Learning Objectives**

- [ ] Split datasets into training and testing sets
- [ ] Standardize and normalize features (Z-score, min-max)
- [ ] Compute pairwise distance matrices (Euclidean, Manhattan, cosine)
- [ ] Implement k-Nearest Neighbors using NumPy broadcasting
- [ ] Implement linear regression with the normal equation
- [ ] Build a gradient descent optimizer from scratch
- [ ] Implement k-means clustering with vectorized distance computations

**Topics Covered**

- Data preprocessing
- Train/test splitting
- Feature scaling
- Distance metrics
- k-NN from scratch
- Linear regression (normal equation + SGD)
- k-means clustering

**Math Foundations**

$ \text{Z-score: } z_i = \frac{x_i - \mu}{\sigma} $

$ \text{Normal equation: } \boldsymbol{\beta} = (\mathbf{X}^T \mathbf{X})^{-1} \mathbf{X}^T \mathbf{y} $

$ \text{Euclidean distance: } d(\mathbf{a}, \mathbf{b}) = \sqrt{\sum_{i} (a_i - b_i)^2} $

```python
# Linear regression with the normal equation
X = np.random.randn(100, 5)
true_beta = np.array([2.0, -1.5, 0.0, 3.0, 0.5])
y = X @ true_beta + 0.1 * np.random.randn(100)

# Solve: β = (X^T X)^{-1} X^T y
beta_hat = np.linalg.inv(X.T @ X) @ X.T @ y
print(f"R² = {1 - np.sum((y - X @ beta_hat)**2) / np.sum((y - y.mean())**2):.4f}")
```

**Exercises:** 10 problems | **Quiz:** 10 questions

---

#### Module 13: Visualization with NumPy {#module-13}

| Detail | Value |
|--------|-------|
| **Week** | 13 |
| **Effort** | 6 hours |
| **Difficulty** | 🟡 Intermediate |

**Description**

Creating publication-quality visualizations from NumPy arrays using Matplotlib, seaborn, and Plotly. 2D and 3D plotting, subplots, colormaps, animations, histograms, contour plots, and image display.

**Learning Objectives**

- [ ] Create line plots, scatter plots, and bar charts from arrays
- [ ] Generate 2D plots: contour, pcolormesh, imshow, surface plots
- [ ] Create histograms and 2D histograms
- [ ] Customize figures with titles, labels, legends, colorbars
- [ ] Create subplots and complex figure layouts
- [ ] Build animations with `matplotlib.animation`
- [ ] Display and annotate image data from arrays

**Topics Covered**

- Matplotlib fundamentals
- 2D array visualization
- Histograms and distributions
- Subplots and layouts
- 3D plotting
- Animations
- Image display

```python
import matplotlib.pyplot as plt

# 2D visualization from a NumPy array
x = np.linspace(-3, 3, 100)
y = np.linspace(-3, 3, 100)
X, Y = np.meshgrid(x, y)
Z = np.sin(np.sqrt(X**2 + Y**2))

plt.figure(figsize=(8, 6))
plt.contourf(X, Y, Z, levels=20, cmap="viridis")
plt.colorbar(label="sin(r)")
plt.title("2D Wave Pattern")
plt.show()
```

**Exercises:** 8 problems | **Quiz:** 10 questions

---

#### Module 14: Working with Scientific Libraries {#module-14}

| Detail | Value |
|--------|-------|
| **Week** | 14 |
| **Effort** | 7 hours |
| **Difficulty** | 🔴 Advanced |

**Description**

Connecting NumPy to the broader scientific Python ecosystem. Integration with SciPy (optimization, interpolation, signal processing), pandas (DataFrame/Series ↔ ndarray), xarray (labeled multi-dimensional arrays), rasterio (geospatial raster I/O), and GDAL.

**Learning Objectives**

- [ ] Use SciPy's `optimize`, `interpolate`, `signal`, and `ndimage` with NumPy arrays
- [ ] Convert between pandas DataFrames and NumPy arrays
- [ ] Work with xarray DataArrays and Datasets backed by NumPy
- [ ] Read/write geospatial rasters with rasterio
- [ ] Perform GDAL operations on numpy arrays
- [ ] Understand array interface protocol (`__array_interface__`)

**Topics Covered**

- SciPy integration
- pandas ↔ NumPy bridge
- xarray for labeled arrays
- rasterio for geospatial data
- GDAL bindings
- The `__array_interface__` protocol

```python
# SciPy optimization example
from scipy.optimize import minimize

def rosenbrock(x):
    return sum(100 * (x[1:] - x[:-1]**2)**2 + (1 - x[:-1])**2)

result = minimize(rosenbrock, x0=np.array([0, 0, 0]), method="Nelder-Mead")
print(f"Minimum at: {result.x}")
```

**Exercises:** 8 problems | **Quiz:** 10 questions

---

#### Module 15: Capstone Projects {#module-15}

| Detail | Value |
|--------|-------|
| **Week** | 15 |
| **Effort** | 12 hours |
| **Difficulty** | 🔴 Advanced |

**Description**

Synthesize everything learned into a capstone project. Choose from provided project briefs or propose your own. Projects involve real-world datasets, require thoughtful application of NumPy, and produce a written report with code, visualizations, and analysis.

**Capstone Project Options**

| # | Project | Domain | Datasets |
|---|---------|--------|----------|
| 1 | Satellite NDVI Time Series Analysis | Remote Sensing | Landsat 8/9, Sentinel-2 |
| 2 | Climate Change Trend Detection | Climatology | ERA5, CMIP6 |
| 3 | Seismic Signal Processing | Geophysics | IRIS seismic waveforms |
| 4 | Hyperspectral Image Classification | Imaging Spectroscopy | AVIRIS, EnMAP |
| 5 | Epidemiological SIR Simulation | Epidemiology | Synthetic + real |
| 6 | Financial Portfolio Optimization | Finance | Market data |
| 7 | Image Compression via SVD | Signal Processing | Any image |

**Learning Objectives**

- [ ] Design and implement a complete NumPy-based analysis pipeline
- [ ] Load, clean, and preprocess real-world datasets
- [ ] Apply appropriate NumPy operations for the problem domain
- [ ] Visualize results effectively
- [ ] Document and present findings in a reproducible notebook

```{admonition} Capstone Deliverables
:class: warning
- Jupyter notebook with complete, documented analysis
- Python module(s) with reusable functions
- Final report (Markdown or PDF) describing methodology and findings
- 15-minute presentation (can be recorded)
```

**Assessment:** Graded on correctness, efficiency, code quality, documentation, and visualizations

---

## 📅 Weekly Schedule Overview

| Week | Module | Topic | Project | Assignment |
|:----:|:------:|-------|:-------:|:----------:|
| 1 | M1 | Introduction to NumPy | — | — |
| 2 | M2 | NumPy Arrays in Depth | — | A1 released |
| 3 | M3 | Creating and Generating Arrays | — | — |
| 4 | M4 | Array Indexing and Slicing | P1 (Climate) | A2 released |
| 5 | M5 | Mathematical Operations | — | A3 released |
| 6 | M6 | Statistics with NumPy | P2 (Rainfall) | — |
| 7 | M7 | Linear Algebra | P3 (Temp) | A4 released |
| 8 | M8 | Random Numbers and Simulation | P4 (DEM) | — |
| 9 | M9 | Array Manipulation and I/O | P5 (Satellite) | A5 released |
| 10 | M10 | Performance Optimization | P6 (NDVI) | — |
| 11 | M11 | Scientific Applications | P7 (Land Cover) | — |
| 12 | M12 | NumPy for Machine Learning | P8 (Hydro) | — |
| 13 | M13 | Visualization | P9 (Env Monitor) | — |
| 14 | M14 | Scientific Libraries | P10 (ML Data) | — |
| 15 | M15 | Capstone Projects | Capstone | Final |

**Mid-course assessment** — after Week 7 (covers M1–M7)  
**Final capstone submission** — end of Week 15

---

## 🎓 Assessment Breakdown

| Component | Weight | Details |
|-----------|--------|---------|
| Module Quizzes (15) | 15% | 10 questions each, auto-graded |
| Assignments (5) | 25% | Weekly, cumulative, instructor-graded |
| Projects (10) | 30% | Best 8 of 10 count |
| Mid-Course Assessment | 10% | Covers M1–M7 |
| Final Capstone | 20% | Comprehensive final project |
| **Total** | **100%** | |

```{admonition} Grading Scale
:class: info
| Grade | Percentage | Description |
|-------|-----------|-------------|
| 🏆 **A** | ≥ 90% | Excellent |
| ⭐ **B** | 80–89% | Good |
| ✅ **C** | 70–79% | Satisfactory |
| 🔄 **D** | 60–69% | Passing |
| ❌ **F** | < 60% | Needs improvement |
```
