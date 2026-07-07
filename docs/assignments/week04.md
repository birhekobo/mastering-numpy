# Week 04 Assignment: Performance, Scientific Apps, and Machine Learning

**Covers Modules 10–12** | Due: [Insert Date]

---

```{admonition} Warning
:class: warning
This assignment requires SciPy and scikit-learn in addition to NumPy. Install them with: `pip install numpy scipy scikit-learn`
```

## Problems

### Problem 1 — Vectorization vs Loops (Performance)
```python
import time
arr = np.random.rand(10_000_000)
```
1. Compute `arr**2 + 3*arr + 1` using a Python for-loop and time it
2. Compute the same using vectorized NumPy operations and time it
3. Report the speedup factor

```{admonition} Note
:class: note
Use `time.perf_counter()` or `%timeit` in a notebook for accurate timing.
```

### Problem 2 — Memory Layout
```python
arr_c = np.array([[1, 2], [3, 4]], order='C')
arr_f = np.array([[1, 2], [3, 4]], order='F')
```
1. Check the flags `.flags.c_contiguous` and `.flags.f_contiguous` for each
2. Use `%timeit` to compare row-wise vs column-wise access speed for both layouts

### Problem 3 — FFT & Signal Processing
```python
import numpy as np
from scipy import signal

t = np.linspace(0, 1, 1000)
x = np.sin(2 * np.pi * 50 * t) + 0.5 * np.sin(2 * np.pi * 120 * t)
```
1. Add Gaussian noise: `x_noisy = x + 0.5 * np.random.randn(len(t))`
2. Compute the FFT of `x_noisy` using `np.fft.fft`
3. Create a frequency vector using `np.fft.fftfreq`
4. Plot the power spectrum (magnitude vs frequency) — identify the 50 Hz and 120 Hz peaks

### Problem 4 — Numerical Integration
```python
from scipy import integrate

def f(x):
    return np.sin(x**2)

# Compute the integral of f(x) from 0 to pi
result, error = integrate.quad(f, 0, np.pi)
```
Explain what `quad` does and why it returns both a result and an error estimate.

### Problem 5 — Optimization
```python
from scipy.optimize import minimize

def rosenbrock(x):
    return sum(100.0 * (x[1:] - x[:-1]**2)**2 + (1 - x[:-1])**2)

result = minimize(rosenbrock, [0, 0, 0], method='Nelder-Mead')
```
1. Run the optimization and report the minimum found
2. Try different initial guesses and compare results

### Problem 6 — Train-Test Split
```python
from sklearn.model_selection import train_test_split
X = np.random.rand(200, 5)
y = np.random.randint(0, 2, 200)
```
Split the data into 80% training and 20% testing using `train_test_split`. Verify the resulting shapes.

### Problem 7 — Feature Scaling
```python
from sklearn.preprocessing import StandardScaler
data = np.array([[100, 0.001], [200, 0.002], [300, 0.003], [400, 0.004]])
```
1. Standardize the data so each feature has mean 0 and variance 1
2. Show the mean and standard deviation before and after scaling

### Problem 8 — NumPy Neural Network (Theory + Code)
```python
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Given inputs X (4x3), weights W1 (3x4), W2 (4x1)
X = np.random.rand(4, 3)
W1 = np.random.randn(3, 4) * 0.1
W2 = np.random.randn(4, 1) * 0.1
```
1. Compute the forward pass: `h = sigmoid(X @ W1)`, `y_pred = sigmoid(h @ W2)`
2. Explain each step in terms of matrix dimensions

---

## Mini-Project — Linear Regression from Scratch (Extra Credit)

Implement linear regression using the normal equation:
```
θ = (Xᵀ X)⁻¹ Xᵀ y
```

1. Generate synthetic data: `y = 3 * x + 7 + noise`
2. Add a column of ones to `X` for the intercept term
3. Compute θ using `np.linalg.inv` and `np.linalg.solve` (two implementations)
4. Predict on new x values and report the slope and intercept

```{admonition} Tip
:class: tip
Using `np.linalg.solve` is numerically more stable than explicitly computing the inverse.
```

---

## Submission Guidelines

- Submit as `.ipynb` (preferred) or `.py` with clear output
- Include timing results, plots (if applicable), and numerical outputs
- Name format: `Week04_YourName.ext`

## Grading Rubric

| Criteria | Points |
|---|---|
| Problem 1 (Performance) | 10 pts |
| Problems 2–3 (Memory & Signal) | 20 pts |
| Problems 4–5 (Integration & Optimization) | 15 pts |
| Problems 6–8 (ML Pipeline) | 30 pts |
| Mini-Project | 15 pts |
| Code quality & documentation | 10 pts |
| **Total** | **100 pts** |
```
