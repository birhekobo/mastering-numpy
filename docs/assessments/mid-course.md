---
title: "Mid-Course Assessment"
---

# Mid-Course Assessment

**Covers Modules 1–8** | **Time Limit: 3 Hours** | **Total Points: 100**

```{admonition} Instructions
:class: warning
- This assessment is **closed book** unless otherwise specified by your instructor.
- You may use a single A4 cheat sheet (both sides) with handwritten notes.
- No internet access during the exam except for accessing NumPy documentation (`numpy.org/doc/stable/`).
- Submit your answers as a single Jupyter Notebook (`.ipynb`) with clearly labeled sections.
- Write **efficient, vectorized NumPy code** — loops over elements will lose points.
```

---

## Part 1: Multiple Choice (40 Points | 2 points each)

Select the **single best answer** for each question.

---

### Section 1.1 — NumPy Fundamentals (Q1–Q5)

**Q1.** What is the primary reason NumPy arrays are faster than Python lists for numerical operations?

A) NumPy is written in C++ rather than Python  
B) NumPy arrays store homogeneous data types in contiguous memory blocks  
C) NumPy uses a just-in-time compiler by default  
D) NumPy automatically parallelizes operations across CPU cores

---

**Q2.** Which of the following creates a 3×4 array filled with 7s using a single function call?

A) `np.array([7] * 12).reshape(3, 4)`  
B) `np.full((3, 4), 7)`  
C) `np.ones((3, 4)) * 7`  
D) `np.tile(7, (3, 4))`

---

**Q3.** What will `np.arange(0, 10, 2.5)` produce?

A) `array([0.0, 2.5, 5.0, 7.5, 10.0])`  
B) `array([0. , 2.5, 5. , 7.5])`  
C) `array([0, 2, 5, 7])`  
D) `array([0.0, 2.5, 5.0, 7.5, 9.0])`

---

**Q4.** What is the default data type (`dtype`) for `np.array([1, 2, 3, 4])` on a 64-bit system?

A) `int32`  
B) `int64`  
C) `float64`  
D) `int_`

---

**Q5.** Given `a = np.array([[1, 2], [3, 4], [5, 6]])`, what is `a.shape`?

A) `(3, 2)`  
B) `(2, 3)`  
C) `(6,)`  
D) `(3,)`

---

### Section 1.2 — Indexing, Slicing, Broadcasting (Q6–Q10)

**Q6.** Given `arr = np.array([10, 20, 30, 40, 50])`, what does `arr[[1, 3]]` return?

A) `array([20, 30])`  
B) `array([10, 40])`  
C) `array([20, 40])`  
D) `array([10, 30, 50])`

---

**Q7.** Which of the following operations will **raise an error** due to broadcasting rules?

A) `np.ones((3, 1)) + np.ones((1, 4))`  
B) `np.ones((3, 4)) + np.ones((4,))`  
C) `np.ones((3, 4)) + np.ones(3)`  
D) `np.ones((3, 4)) + np.ones((3, 1))`

---

**Q8.** What is the result of `np.where(np.array([True, False, True, False]), [1, 2, 3, 4], [10, 20, 30, 40])`?

A) `array([1, 20, 3, 40])`  
B) `array([10, 2, 30, 4])`  
C) `array([1, 2, 3, 4])`  
D) `array([10, 20, 30, 40])`

---

**Q9.** After `x = np.array([1, 2, 3]); y = x[:2]; y[0] = 99`, what is `x[0]`?

A) `1`  
B) `99`  
C) `2`  
D) `array([99, 2])`

---

**Q10.** Which expression computes the dot product of vectors `a` and `b` using NumPy?

A) `a * b`  
B) `np.multiply(a, b)`  
C) `a @ b`  
D) `np.cross(a, b)`

---

### Section 1.3 — Statistics and Linear Algebra (Q11–Q15)

**Q11.** Which function computes the covariance matrix from a 2D array where rows are observations?

A) `np.covariance`  
B) `np.cov`  
C) `np.corrcoef`  
D) `np.variance`

---

**Q12.** What does `np.linalg.det(A)` return for a singular matrix `A`?

A) `1`  
B) `0`  
C) `inf`  
D) `None`

---

**Q13.** Given `A` of shape `(m, n)` and `b` of shape `(m,)`, which solves the linear system $\mathbf{A}\mathbf{x} = \mathbf{b}$ in the least-squares sense when $m > n$?

A) `np.linalg.solve(A, b)`  
B) `np.linalg.lstsq(A, b)`  
C) `np.linalg.inv(A) @ b`  
D) `b / A`

---

**Q14.** Which of the following is **not** a valid method for computing the standard deviation of an array `x`?

A) `np.std(x)`  
B) `x.std()`  
C) `np.sqrt(np.var(x))`  
D) `np.std(x, axis=0)`  
E) `np.sigma(x)`

---

**Q15.** The eigenvectors of a covariance matrix represent:

A) The original data points  
B) The principal components (directions of maximum variance)  
C) The mean of the data  
D) The explained variance ratio

---

### Section 1.4 — Random Numbers and Simulation (Q16–Q20)

**Q16.** What is the recommended way to create a random number generator in modern NumPy?

A) `np.random.RandomState(seed=42)`  
B) `np.random.default_rng(seed=42)`  
C) `np.random.seed(42)`  
D) `np.random.Generator(42)`

---

**Q17.** Which distribution should you use to model the number of times a 6 appears when rolling a fair die 100 times?

A) Normal  
B) Poisson  
C) Binomial  
D) Uniform

---

**Q18.** What does `rng.permuted(arr, axis=0)` do?

A) Shuffles the array in-place along axis 0  
B) Returns a shuffled copy of the array along axis 0, independent for each column  
C) Returns a sorted version of the array  
D) Randomly permutes the entire array as a flat vector

---

**Q19.** In a Monte Carlo simulation estimating $\pi$ by random point sampling, the estimate converges at rate:

A) $O(1/\sqrt{N})$  
B) $O(1/N)$  
C) $O(1/N^2)$  
D) $O(\log N)$

---

**Q20.** Given `rng = np.random.default_rng(2024)`, what is `rng.uniform(0, 10, 5).shape`?

A) `(5,)`  
B) `(1, 5)`  
C) `(5, 1)`  
D) `(0, 10, 5)`

---

## Part 2: Coding Problems (30 Points | 6 points each)

Write **vectorized NumPy code** for each problem. No explicit Python loops (`for`, `while`) unless explicitly allowed.

---

### Problem 1 — Array Manipulation (6 pts)

Create an 8×8 checkerboard pattern of 0s and 1s, then reverse the colors (swap 0↔1) in the bottom-right 4×4 quadrant.

```python
import numpy as np
# Your code here

# Expected output (top-left 4x4):
# [[1 0 1 0]
#  [0 1 0 1]
#  [1 0 1 0]
#  [0 1 0 1]]
```

---

### Problem 2 — Statistical Summary (6 pts)

Given a 2D array `data` of shape `(n_rows, n_cols)` where some entries may be `np.nan`, compute:

- Row-wise means (ignoring NaN)
- Column-wise standard deviations (ignoring NaN)
- The global median (ignoring NaN)

Return a dictionary with keys `"row_means"`, `"col_stds"`, `"global_median"`.

```python
def robust_summary(data):
    """Return dictionary of NaN-robust statistics."""
    # Your code here
    pass
```

---

### Problem 3 — Linear Regression with Normal Equation (6 pts)

Implement a function that fits a linear regression model using the normal equation:

$$\boldsymbol{\beta} = (\mathbf{X}^T \mathbf{X})^{-1} \mathbf{X}^T \mathbf{y}$$

Include an intercept term. Return the coefficients and the R² score.

```python
def linear_regression(X, y):
    """
    Fit linear regression using the normal equation.
    
    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
    y : ndarray of shape (n_samples,)
    
    Returns
    -------
    beta : ndarray of shape (n_features + 1,)  # includes intercept
    r2 : float
    """
    # Your code here
    pass
```

---

### Problem 4 — Monte Carlo Option Pricing (6 pts)

Use Monte Carlo simulation to price a European call option. Simulate $N = 100{,}000$ price paths.

$$\text{Payoff} = \max(S_T - K, 0), \quad S_T = S_0 \exp\left((r - \frac{1}{2}\sigma^2)T + \sigma\sqrt{T} \cdot z\right), \quad z \sim \mathcal{N}(0, 1)$$

```python
def european_call_price(S0, K, T, r, sigma, n_sims=100_000):
    """Return the estimated call price and 95% confidence interval."""
    # Your code here
    pass
```

---

### Problem 5 — Image Compression via SVD (6 pts)

Implement image compression using truncated SVD. Given a grayscale image as a 2D array, keep only the top $k$ singular values and reconstruct.

```python
def compress_svd(image, k):
    """
    Compress image using k-rank SVD approximation.
    
    Parameters
    ----------
    image : ndarray of shape (M, N)
    k : int, number of singular values to keep
    
    Returns
    -------
    compressed : ndarray of shape (M, N)
    compression_ratio : float
    """
    # Your code here
    pass
```

---

## Part 3: Mini-Project — Climate Data Analysis (30 Points)

You are given three synthetic climate datasets for a fictional region over 10 years (2020–2029):

- **`temperatures.npy`**: shape `(120, 50, 80)` — monthly average temperatures (°C) for 120 months on a 50×80 grid.
- **`precipitation.npy`**: shape `(120, 50, 80)` — monthly total precipitation (mm).
- **`elevation.npy`**: shape `(50, 80)` — elevation in meters.

### Your Tasks

**Task A — Climatology (6 pts)**

Compute and visualize:
- The **annual mean temperature** for each year (10 values).
- The **seasonal cycle** by averaging all Januaries, Februaries, etc. (12 values).
- Identify the warmest and coldest year.

**Task B — Trend Detection (6 pts)**

Perform linear regression (using the normal equation from Problem 3) on the spatially averaged temperature time series. Report:
- The slope (°C/year) and its 95% confidence interval.
- Whether the trend is statistically significant ($p < 0.05$).

**Task C — Extreme Event Analysis (6 pts)**

Define a heatwave as 3+ consecutive months where the spatially averaged temperature exceeds the 90th percentile of the monthly climatology. Identify:
- All heatwave events (start month, end month, duration).
- The total number of heatwave months per year.

**Task D — Precipitation-Temperature Relationship (6 pts)**

- Compute the spatial correlation between mean annual temperature and total annual precipitation across all grid cells.
- Identify regions where precipitation is highest when temperatures are highest (positive correlation) and vice versa.

**Task E — Summary Dashboard (6 pts)**

Create a text-based summary output and at least **two meaningful visualizations** using Matplotlib:
1. A time series plot with temperature (line) and precipitation (bars).
2. A spatial map of the 10-year mean temperature or total precipitation.

```{admonition} Grading Note
:class: info
Points are awarded for correct vectorized NumPy implementation, clear code organization, proper handling of edge cases, and meaningful visualizations with labeled axes and titles.
```

---

## Grading Rubric

| Section | Component | Points |
|---------|-----------|:------:|
| **Part 1** | Multiple Choice (20 × 2 pts) | 40 |
| **Part 2** | Problem 1 — Checkerboard | 6 |
| | Problem 2 — Robust Summary | 6 |
| | Problem 3 — Linear Regression | 6 |
| | Problem 4 — Monte Carlo Pricing | 6 |
| | Problem 5 — SVD Compression | 6 |
| **Part 3** | Task A — Climatology | 6 |
| | Task B — Trend Detection | 6 |
| | Task C — Extreme Events | 6 |
| | Task D — Precip-Temp Relationship | 6 |
| | Task E — Dashboard & Visualizations | 6 |
| | **Total** | **100** |

**Deductions:**

| Violation | Penalty |
|-----------|:-------:|
| Explicit Python loop when vectorized solution exists | −2 pts per instance |
| Missing axis labels or titles on plots | −1 pt per plot |
| No comments or docstrings | −3 pts |
| Code does not run due to syntax errors | −5 pts per broken cell |

## Passing Criteria

| Grade | Percentage | Requirement |
|-------|:----------:|-------------|
| **A** | ≥ 90% | Excellence — efficient, correct, well-documented |
| **B** | 80–89% | Good — mostly correct, minor inefficiencies |
| **C** | 70–79% | Satisfactory — core concepts understood |
| **D** | 60–69% | Passing — fundamental concepts demonstrated |
| **F** | < 60% | Needs improvement |

**Minimum passing score: 60%** (60/100 points).

Students scoring below 60% should review Modules 1–8 and may retake once after a minimum 2-week study period.

```{admonition} Honor Code
:class: danger
By submitting this assessment, you affirm that the work is your own. Any evidence of plagiarism or unauthorized collaboration will result in a score of zero and可能 lead to course dismissal.
```
