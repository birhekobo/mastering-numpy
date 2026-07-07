# Week 03 Assignment: Linear Algebra, Random, and Array Manipulation

**Covers Modules 7–9** | Due: [Insert Date]

---

```{admonition} Note
:class: note
This week focuses on matrix operations, random sampling, and array transformation techniques.
```

## Problems

### Problem 1 — Matrix Operations (Theory)
Given matrices A (2x3) and B (3x2), answer:
1. Is `A @ B` defined? What is the shape of the result?
2. Is `B @ A` defined? What is the shape of the result?
3. What is the difference between `np.dot(A, B)` and `A @ B`?

### Problem 2 — Linear Algebra
```python
A = np.array([[2, 1], [1, 3]])
b = np.array([5, 6])
```
1. Compute the determinant of A
2. Find the inverse of A
3. Solve the linear system `Ax = b` using `np.linalg.solve`
4. Verify the solution by computing `A @ x` and comparing with `b`

### Problem 3 — Eigen decomposition
```python
M = np.array([[4, -2], [1, 1]])
```
1. Compute eigenvalues and eigenvectors using `np.linalg.eig`
2. Verify that `M @ v = λ * v` for each eigenvalue-eigenvector pair

### Problem 4 — Random Sampling
Using `np.random` (seeded with `42` for reproducibility):
1. Generate 1000 samples from a standard normal distribution
2. Generate 500 random integers between 1 and 100
3. Generate a 5x5 matrix of random floats uniformly distributed in `[0, 1)`
4. Shuffle a 1D array of `[1, 2, 3, 4, 5]` randomly (use `np.random.shuffle`)

### Problem 5 — Random Distributions
```python
rng = np.random.default_rng(2024)
```
Using the new Generator API:
1. Generate 100 samples from a binomial distribution with n=10, p=0.5
2. Generate 100 samples from a Poisson distribution with lambda=3
3. Compute the mean and variance of each sample set and compare with theoretical values

### Problem 6 — Array Reshaping & Stacking
```python
arr = np.arange(12)
```
1. Reshape `arr` into a 3x4 matrix
2. Reshape into a 2x2x3 tensor
3. Stack `arr` with itself horizontally (`np.hstack`)
4. Stack `arr` with itself vertically (`np.vstack`)
5. Split the 3x4 matrix into 3 separate 1x4 row arrays

### Problem 7 — Advanced Manipulation
```python
a = np.array([1, 2, 3, 4])
b = np.array([10, 20, 30, 40])
```
1. Concatenate `a` and `b`
2. Use `np.newaxis` to convert `a` into a column vector and compute the outer product with `b`
3. Tile `a` 3 times using `np.tile`
4. Repeat each element of `a` 3 times using `np.repeat`

---

## Mini-Project — Monte Carlo Pi Estimation (Extra Credit)

Estimate π using a Monte Carlo method:

1. Generate N random points (x, y) in the unit square `[0, 1] × [0, 1]`
2. Count how many fall inside the unit quarter-circle (`x² + y² ≤ 1`)
3. Estimate π as `4 × (points inside circle) / N`
4. Run for N = 10³, 10⁴, 10⁵, 10⁶ and report how the estimate improves

```{admonition} Tip
:class: tip
Use `np.random.uniform` or the Generator API. Use vectorized operations — do NOT loop over points.
```

---

## Submission Guidelines

- Submit as `.py` or `.ipynb`
- Use `np.random.seed()` or `default_rng` for reproducibility
- Show numerical outputs for all computations
- Name format: `Week03_YourName.ext`

## Grading Rubric

| Criteria | Points |
|---|---|
| Problems 1–3 (Linear Algebra) | 30 pts |
| Problems 4–5 (Random) | 20 pts |
| Problems 6–7 (Array Manipulation) | 25 pts |
| Mini-Project | 15 pts |
| Code quality & vectorization | 10 pts |
| **Total** | **100 pts** |
```
