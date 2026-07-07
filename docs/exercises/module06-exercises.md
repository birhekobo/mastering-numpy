# Module 6: Statistical Analysis with NumPy — Exercises

## Exercise 1: Basic Statistics
Given `arr = np.array([23, 45, 67, 12, 89, 34, 56, 78, 90, 11])`, compute mean, median, standard deviation, and variance.

```{admonition} Tip
:class: tip
Use `np.mean()`, `np.median()`, `np.std()`, `np.var()`.
```

**Expected output:**
```
Mean:  50.5
Median: 50.5
Std:   26.77
Var:   716.85
```

## Exercise 2: Percentiles and Quartiles
From the same array, compute the 25th, 50th, and 75th percentiles.

```{admonition} Tip
:class: tip
`np.percentile(arr, [25, 50, 75])` returns all three at once.
```

**Expected output:**
```
25%: 29.75   50%: 50.5   75%: 71.25
```

## Exercise 3: Correlation Matrix
Given `data = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]])`, compute the correlation matrix using `np.corrcoef`. Treat each row as a variable.

```{admonition} Tip
:class: tip
`np.corrcoef(data)` returns a 3x3 matrix. Use `rowvar=True` (default).
```

**Expected output:**
```
[[1. 1. 1.]
 [1. 1. 1.]
 [1. 1. 1.]]
```

## Exercise 4: Covariance Matrix
Generate two related datasets: `x = np.random.rand(100)` and `y = 2 * x + np.random.normal(0, 0.1, 100)`. Compute the covariance matrix and interpret the off-diagonal value.

```{admonition} Tip
:class: tip
`np.cov(x, y)` returns a 2x2 matrix.
```

**Expected output (approximate):**
```
Covariance matrix:
[[0.086  0.170]
 [0.170  0.350]]
```

## Exercise 5: Moving Average (SMA)
Given `prices = np.array([10, 12, 11, 14, 13, 15, 16, 14, 17, 18])`, compute a 3-period simple moving average using `np.convolve`.

```{admonition} Tip
:class: tip
Use `np.convolve(prices, np.ones(3)/3, mode='valid')`.
```

**Expected output:**
```
SMA(3): [11.   12.33 12.67 14.   14.67 15.   15.67 16.33]
```

## Exercise 6: Outlier Detection — IQR Method
Given `arr = np.array([10, 12, 13, 15, 16, 18, 20, 22, 25, 30, 100, 110])`, detect outliers using the IQR method (values below Q1-1.5*IQR or above Q3+1.5*IQR).

```{admonition} Tip
:class: tip
Compute Q1, Q3 with `np.percentile`, then `iqr = Q3 - Q1`. Find outliers with boolean indexing.
```

**Expected output:**
```
Q1: 14.25, Q3: 26.25, IQR: 12.0
Outliers: [100 110]
```

## Exercise 7: Z-Score Outlier Detection
For the same array, compute z-scores `(arr - mean) / std` and flag values where |z| > 2.

```{admonition} Tip
:class: tip
`z = np.abs((arr - arr.mean()) / arr.std())`. Then `arr[z > 2]`.
```

**Expected output:**
```
Z-scores > 2: [100 110]
```

## Exercise 8: Descriptive Statistics by Category
Given `categories = np.array(['A', 'A', 'B', 'B', 'C', 'C'])` and `values = np.array([10, 20, 15, 25, 30, 35])`, compute the mean for each category using `np.unique` and boolean masking.

```{admonition} Tip
:class: tip
Loop over `np.unique(categories)` and use `values[categories == cat].mean()`.
```

**Expected output:**
```
A: 15.0  B: 20.0  C: 32.5
```

## Exercise 9: Running Statistics
Create `arr = np.random.randn(1000)`. Compute and plot (conceptually) the running mean as each new element is added using `np.cumsum` and `np.arange`.

```{admonition} Tip
:class: tip
Running mean = `np.cumsum(arr) / np.arange(1, len(arr)+1)`.
```

**Expected output (first 10 values, approximate):**
```
Running mean (first 10): [-0.24  0.16 -0.08 -0.12  0.03  0.11  0.05  0.09  0.07  0.06]
```

## Exercise 10: Challenge — Portfolio Risk
Given three asset returns `returns = np.array([[0.05, 0.02, -0.01], [0.03, 0.04, 0.01], [0.06, 0.01, 0.02], ...])` with shape `(252, 3)` (simulate with `np.random.randn(252, 3) * 0.02`), compute:
1. The covariance matrix
2. Portfolio variance for equal weights: `w = np.array([1/3, 1/3, 1/3])`
3. Portfolio standard deviation (risk)

```{admonition} Tip
:class: tip
Portfolio variance = `w @ cov @ w`. Portfolio risk = `sqrt(variance)`. Use `@` for matrix multiplication.
```

**Expected output (approximate):**
```
Covariance matrix:
[[0.0004 0.0001 0.0000]
 [0.0001 0.0004 0.0001]
 [0.0000 0.0001 0.0004]]
Portfolio variance: 0.00020
Portfolio risk (std): 0.0141
```
