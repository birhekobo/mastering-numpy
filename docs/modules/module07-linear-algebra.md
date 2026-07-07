---
title: "Module 7: Linear Algebra"
---

# Module 7: Linear Algebra

## Learning Objectives

- [ ] Perform matrix multiplication using `@` operator and `np.dot`
- [ ] Compute dot products, cross products, and outer products
- [ ] Calculate matrix inverses and understand when they exist
- [ ] Find eigenvalues and eigenvectors for matrix diagonalization
- [ ] Perform Singular Value Decomposition (SVD) and understand its applications
- [ ] Compute determinants and use them to assess matrix properties
- [ ] Solve systems of linear equations with `np.linalg.solve`
- [ ] Use QR, Cholesky, and LU decompositions
- [ ] Compute matrix norms and condition numbers
- [ ] Apply linear algebra to linear regression and PCA

---

## Introduction to `np.linalg`

NumPy's `np.linalg` submodule wraps high-performance linear algebra routines from **BLAS** (Basic Linear Algebra Subprograms) and **LAPACK** (Linear Algebra PACKage) — the same libraries powering MATLAB, R, and SciPy.

```{admonition} note
:class: note
NumPy is typically compiled against optimized BLAS libraries like **OpenBLAS**, **MKL** (Intel), or **BLIS**. These libraries automatically use multiple CPU cores and SIMD instructions. You can check your BLAS backend with: `np.show_config()`.
```

```python
import numpy as np

# Check BLAS/LAPACK info
print(f"NumPy version: {np.__version__}")
```

```{admonition} tip
:class: tip
For maximum performance in linear algebra, consider installing NumPy with the Intel MKL backend (`pip install mkl numpy`) or using conda's `conda install numpy blas=*=*mkl*`. This can deliver 2-5x speedups on Intel hardware.
```

---

## Matrix Multiplication

### The `@` Operator and `np.dot`

Matrix multiplication is fundamentally different from element-wise multiplication. For matrices $A \in \mathbb{R}^{m \times n}$ and $B \in \mathbb{R}^{n \times p}$:

$$
(AB)_{ij} = \sum_{k=1}^{n} A_{ik} B_{kj}
$$

```python
# Define matrices
A = np.array([[1, 2],
              [3, 4]])   # shape (2, 2)

B = np.array([[5, 6, 7],
              [8, 9, 10]])  # shape (2, 3)

# Matrix multiplication — three equivalent forms
C1 = A @ B
C2 = np.dot(A, B)
C3 = A.dot(B)

print("A @ B:")
print(C1)
print(f"Shape: {C1.shape}")  # (2, 3)

# Verify by hand: C[0,0] = 1*5 + 2*8 = 21
print(f"C[0,0] = 1*5 + 2*8 = {C1[0,0]}")
```

```{tab} @ operator (Python 3.5+)
```python
# Recommended for readability
result = A @ B
```
```

```{tab} np.dot
```python
# Equivalent, more explicit
result = np.dot(A, B)
```
```

```{tab} Method form
```python
# Instance method
result = A.dot(B)
```
```

### Matrix Multiplication is Not Commutative

In general, $AB \neq BA$. Even when both products are defined, they rarely give the same result:

```python
A = np.array([[1, 2],
              [3, 4]])
B = np.array([[0, 1],
              [1, 0]])

print("A @ B:")
print(A @ B)
print("\nB @ A:")
print(B @ A)
```

```{admonition} warning
:class: warning
Confusing `*` (element-wise) with `@` (matrix multiplication) is one of the most common NumPy bugs. For 2D arrays, `A * B` is element-wise (Hadamard product), while `A @ B` is matrix multiplication. For 1D arrays, `*` is element-wise and `@` computes the dot product.
```

### Matrix-Vector Multiplication

A matrix times a vector produces another vector. For $A \in \mathbb{R}^{m \times n}$ and $\mathbf{x} \in \mathbb{R}^{n}$:

```python
A = np.array([[1, 2, 3],
              [4, 5, 6]])    # (2, 3)
x = np.array([1, 2, 3])     # (3,)

y = A @ x                    # (2,)
print(f"Matrix @ vector: {y}")  # [14 32]
# y[0] = 1*1 + 2*2 + 3*3 = 14
# y[1] = 4*1 + 5*2 + 6*3 = 32
```

---

## Dot Product, Cross Product, and Outer Product

### Dot Product — `np.dot`, `np.vdot`

The dot product of two vectors $\mathbf{a}, \mathbf{b} \in \mathbb{R}^n$:

$$
\mathbf{a} \cdot \mathbf{b} = \sum_{i=1}^{n} a_i b_i
$$

```python
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])

dot1 = np.dot(a, b)
dot2 = a @ b
dot3 = np.vdot(a, b)  # conjugate dot product (for complex)
print(f"Dot product: {dot1}")  # 1*4 + 2*5 + 3*6 = 32
```

```{admonition} note
:class: note
`np.vdot` works identically to `np.dot` for real-valued arrays. For complex arrays, `np.vdot` conjugates the first argument, matching the mathematical inner product definition.
```

### Cross Product — `np.cross`

The cross product of two 3D vectors produces a vector perpendicular to both:

$$
\mathbf{a} \times \mathbf{b} = \begin{vmatrix}
\mathbf{i} & \mathbf{j} & \mathbf{k} \\
a_1 & a_2 & a_3 \\
b_1 & b_2 & b_3
\end{vmatrix}
= (a_2 b_3 - a_3 b_2, \; a_3 b_1 - a_1 b_3, \; a_1 b_2 - a_2 b_1)
$$

```python
a = np.array([1, 0, 0])   # x-axis unit vector
b = np.array([0, 1, 0])   # y-axis unit vector

cross = np.cross(a, b)
print(f"Cross product: {cross}")  # [0, 0, 1] — z-axis

# Magnitude = area of parallelogram
magnitude = np.linalg.norm(cross)
print(f"Magnitude: {magnitude}")  # 1.0 = |a||b|sin(90°)
```

### Outer Product — `np.outer`

The outer product of $\mathbf{a} \in \mathbb{R}^m$ and $\mathbf{b} \in \mathbb{R}^n$ produces a matrix:

$$
(\mathbf{a} \otimes \mathbf{b})_{ij} = a_i b_j
$$

```python
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])

outer = np.outer(a, b)
print("Outer product:")
print(outer)
# [[ 4  5  6]
#  [ 8 10 12]
#  [12 15 18]]
```

---

## Matrix Inverse — `np.linalg.inv`

For a square matrix $A$, the inverse $A^{-1}$ satisfies $A A^{-1} = A^{-1} A = I$.

```python
A = np.array([[4, 7],
              [2, 6]])

A_inv = np.linalg.inv(A)
print("Inverse of A:")
print(A_inv)

# Verify: A @ A_inv should be identity
identity_check = A @ A_inv
print("\nA @ A_inv (should be identity):")
print(np.round(identity_check, 12))
```

```{admonition} danger
:class: danger
Not all matrices are invertible! A matrix must be:
1. **Square** (same number of rows and columns)
2. **Full rank** (determinant ≠ 0, no linearly dependent rows/columns)

Singular (non-invertible) matrices will raise `np.linalg.LinAlgError`.
```

```python
# This will raise an error
try:
    singular = np.array([[1, 2],
                         [2, 4]])  # row2 = 2 * row1
    np.linalg.inv(singular)
except np.linalg.LinAlgError as e:
    print(f"Error: {e}")

# Use pinv for pseudo-inverse (works on any matrix)
pseudo_inv = np.linalg.pinv(singular)
print(f"Pseudo-inverse:\n{pseudo_inv}")
```

### Solving $A\mathbf{x} = \mathbf{b}$ with `np.linalg.solve`

Using the inverse directly is numerically unstable and slow. Instead, use `np.linalg.solve`:

```python
A = np.array([[3, 1],
              [1, 2]])
b = np.array([9, 8])

# Solve Ax = b
x = np.linalg.solve(A, b)
print(f"Solution x = {x}")

# Verify
print(f"Ax = {A @ x}")  # should be [9, 8]
```

```{tab} Using solve (recommended)
```python
x = np.linalg.solve(A, b)  # Fast, stable, O(n³)
```
```

```{tab} Using inverse (not recommended)
```python
x = np.linalg.inv(A) @ b   # Slower, less stable, O(n³ + n²)
```
```

```{admonition} tip
:class: tip
Always use `np.linalg.solve` rather than `inv @ b`. The solve routine uses **LU decomposition with partial pivoting**, which is both faster and more numerically stable than computing the inverse explicitly. For large systems, the difference can be dramatic.
```

---

## Eigenvalues and Eigenvectors — `np.linalg.eig`

For a square matrix $A$, an eigenvector $\mathbf{v}$ and eigenvalue $\lambda$ satisfy:

$$
A \mathbf{v} = \lambda \mathbf{v}
$$

Geometrically, eigenvectors are directions that are only **scaled** (not rotated) by the transformation $A$.

```python
A = np.array([[4, -2],
              [1,  1]])

eigenvalues, eigenvectors = np.linalg.eig(A)

print("Eigenvalues:", eigenvalues)
print("Eigenvectors (columns):")
print(eigenvectors)

# Verify: A @ v = λv for each eigenpair
for i in range(len(eigenvalues)):
    λ = eigenvalues[i]
    v = eigenvectors[:, i]
    lhs = A @ v
    rhs = λ * v
    print(f"\nEigenpair {i}:")
    print(f"  Av = {lhs}")
    print(f"  λv = {rhs}")
    print(f"  Match: {np.allclose(lhs, rhs)}")
```

### Real Symmetric Matrices

For symmetric matrices ($A = A^T$), eigenvalues are real and eigenvectors are orthogonal:

```python
# Symmetric matrix with known properties
A_sym = np.array([[2, -1, 0],
                  [-1, 2, -1],
                  [0, -1, 2]])

eigvals, eigvecs = np.linalg.eigh(A_sym)  # specialized for symmetric/Hermitian

print("Eigenvalues (sorted):", eigvals)
print("Orthogonal check (should be identity):")
print(np.round(eigvecs.T @ eigvecs, 10))
```

```{admonition} note
:class: note
Use `np.linalg.eigh` instead of `np.linalg.eig` for symmetric/Hermitian matrices. It is faster and guarantees real eigenvalues and orthogonal eigenvectors. For general (non-symmetric) matrices, use `np.linalg.eig`.
```

### Applications: Principal Component Analysis (PCA)

PCA finds the directions of maximum variance in data by computing eigenvectors of the covariance matrix:

```python
# Generate correlated 2D data
rng = np.random.default_rng(42)
X = rng.multivariate_normal(
    mean=[0, 0],
    cov=[[3, 2],
         [2, 2]],
    size=100
)

# Center the data
X_centered = X - X.mean(axis=0)

# Covariance matrix
cov = np.cov(X_centered, rowvar=False)

# Eigen decomposition
eigvals, eigvecs = np.linalg.eigh(cov)

# Principal components (sorted by eigenvalue magnitude)
idx = np.argsort(eigvals)[::-1]
pc1 = eigvecs[:, idx[0]]
pc2 = eigvecs[:, idx[1]]

print("Principal Component 1:", pc1)
print("Principal Component 2:", pc2)
print(f"Explained variance ratio: {eigvals[idx] / eigvals.sum()}")
```

---

## Singular Value Decomposition — `np.linalg.svd`

SVD factorizes any matrix $A \in \mathbb{R}^{m \times n}$:

$$
A = U \Sigma V^T
$$

where $U$ and $V$ are orthogonal matrices and $\Sigma$ is diagonal with **singular values** $\sigma_1 \geq \sigma_2 \geq \ldots \geq \sigma_r > 0$.

```python
A = np.array([[1, 2, 3],
              [4, 5, 6],
              [7, 8, 9]], dtype=float)

U, s, Vt = np.linalg.svd(A)

print("U shape:", U.shape)      # (3, 3)
print("Singular values:", s)    # array
print("Vt shape:", Vt.shape)    # (3, 3)

# Reconstruct (full)
Sigma = np.zeros((3, 3))
np.fill_diagonal(Sigma, s)
A_reconstructed = U @ Sigma @ Vt
print("Reconstruction error:", np.linalg.norm(A - A_reconstructed))
```

### Low-Rank Approximation

SVD enables data compression by keeping only the top $k$ singular values:

```python
def low_rank_approx(A, k):
    """Best rank-k approximation via truncated SVD."""
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    return U[:, :k] @ np.diag(s[:k]) @ Vt[:k, :]

# Keep top 2 singular values out of 3
A_approx = low_rank_approx(A, 2)
print(f"Original rank: {np.linalg.matrix_rank(A)}")
print(f"Approximation error: {np.linalg.norm(A - A_approx):.4f}")
```

```{admonition} tip
:class: tip
SVD is the workhorse of **dimensionality reduction**, **recommendation systems** (Netflix Prize), **image compression**, **latent semantic analysis** (NLP), and **denoising**. For large matrices, consider `sklearn.decomposition.TruncatedSVD` which uses randomized algorithms.
```

---

## Determinants — `np.linalg.det`

The determinant is a scalar that captures the "volume scaling factor" of a linear transformation:

```python
A = np.array([[3, 4],
              [5, 6]])

det = np.linalg.det(A)
print(f"Determinant: {det}")  # 3*6 - 4*5 = -2

# Determinant of singular matrix
B = np.array([[1, 2],
              [2, 4]])
det_B = np.linalg.det(B)
print(f"Determinant of singular matrix: {det_B}")  # near 0
```

Geometric interpretation:
- $|\det(A)| = 0$: transformation collapses space (singular)
- $|\det(A)| > 0$: transformation preserves orientation
- $|\det(A)| < 0$: transformation flips orientation

---

## Solving Linear Systems — `np.linalg.solve`

### Multiple Right-Hand Sides

```python
A = np.array([[3, 1, -1],
              [2, -2, 1],
              [1, 1, 2]])

# Multiple b vectors as columns
B = np.array([[1, 4],
              [-2, 3],
              [3, -1]])

X = np.linalg.solve(A, B)
print("Solutions X (each column is a solution):")
print(X)

# Verify
print("A @ X (should equal B):")
print(A @ X)
```

### Ill-Conditioned Systems

```python
# Nearly singular matrix (Hilbert matrix)
n = 10
H = np.array([[1 / (i + j + 1) for j in range(n)] for i in range(n)])
b = np.ones(n)

# Condition number
cond_H = np.linalg.cond(H)
print(f"Condition number: {cond_H:.2e}")

# Solve — small perturbations in b cause large errors in x
b_noisy = b + 1e-6 * np.random.randn(n)
x_exact = np.linalg.solve(H, b)
x_noisy = np.linalg.solve(H, b_noisy)

error = np.linalg.norm(x_exact - x_noisy) / np.linalg.norm(x_exact)
print(f"Relative error in solution: {error:.2e}")
```

```{admonition} warning
:class: warning
A large condition number ($> 10^6$) indicates an ill-conditioned system where small input errors cause large output errors. Always check `np.linalg.cond(A)` when solving linear systems.
```

---

## QR, Cholesky, and LU Decompositions

### QR Decomposition — `np.linalg.qr`

Factorizes $A = QR$ where $Q$ is orthogonal and $R$ is upper triangular:

```python
A = np.array([[1, 2],
              [3, 4],
              [5, 6]], dtype=float)

Q, R = np.linalg.qr(A)
print("Q shape:", Q.shape)  # (3, 3) or (3, 2) with mode='reduced'
print("R shape:", R.shape)

# Q is orthogonal
print("Q^T Q ≈ I:")
print(np.round(Q.T @ Q, 10))

# Reconstruct
print("QR ≈ A:", np.allclose(Q @ R, A))
```

### Cholesky Decomposition — `np.linalg.cholesky`

For positive definite symmetric matrices, $A = L L^T$ where $L$ is lower triangular:

```python
A = np.array([[4, 2],
              [2, 3]])  # positive definite

L = np.linalg.cholesky(A)
print("Lower triangular L:")
print(L)

# Verify
print("L @ L^T (should equal A):")
print(L @ L.T)
```

```{admonition} note
:class: note
Cholesky is **twice as fast** as LU for symmetric positive definite matrices. It's the method of choice for solving normal equations in linear regression: $X^T X \beta = X^T y$.
```

### LU Decomposition

NumPy doesn't provide a direct `lu` function, but SciPy does. Here's a simple implementation:

```python
def lu_decomposition(A):
    """Simple LU decomposition with partial pivoting."""
    n = A.shape[0]
    L = np.eye(n)
    U = A.copy()
    P = np.eye(n)

    for i in range(n):
        # Partial pivoting
        max_row = np.argmax(np.abs(U[i:, i])) + i
        if max_row != i:
            U[[i, max_row]] = U[[max_row, i]]
            P[[i, max_row]] = P[[max_row, i]]
            if i > 0:
                L[[i, max_row], :i] = L[[max_row, i], :i]

        # Elimination
        for j in range(i + 1, n):
            factor = U[j, i] / U[i, i]
            L[j, i] = factor
            U[j, i:] -= factor * U[i, i:]

    return P, L, U

A = np.array([[2, 1, 1],
              [4, 3, 3],
              [8, 7, 9]], dtype=float)
P, L, U = lu_decomposition(A)
print("PA = LU:", np.allclose(P @ A, L @ U))
```

---

## Matrix Norms and Condition Numbers

### Norms — `np.linalg.norm`

```python
# Vector norms
v = np.array([3, -4])
print(f"L1 norm: {np.linalg.norm(v, ord=1)}")     # |3| + |-4| = 7
print(f"L2 norm: {np.linalg.norm(v, ord=2)}")     # sqrt(3² + 4²) = 5
print(f"L∞ norm: {np.linalg.norm(v, ord=np.inf)}")  # max(|3|, |-4|) = 4

# Matrix norms
A = np.array([[1, 2],
              [3, 4]])
print(f"\nFrobenius norm: {np.linalg.norm(A, ord='fro')}")  # sqrt(sum of squares)
print(f"Spectral norm: {np.linalg.norm(A, ord=2)}")  # largest singular value
```

### Condition Numbers — `np.linalg.cond`

The condition number measures how sensitive a matrix is to numerical errors:

$$
\kappa(A) = \|A\| \cdot \|A^{-1}\|
$$

```python
# Well-conditioned
A_well = np.array([[1, 0],
                   [0, 1]])
print(f"Well-conditioned: {np.linalg.cond(A_well):.2f}")

# Poorly conditioned
A_poor = np.array([[1, 1],
                   [1, 1.0001]])
print(f"Poorly conditioned: {np.linalg.cond(A_poor):.2f}")
```

```{admonition} tip
:class: tip
As a rule of thumb: $\log_{10}(\kappa(A))$ is approximately the number of digits of precision you lose. If $\kappa(A) \approx 10^{12}$ and you're using float64 (~16 digits), you only have ~4 reliable digits.
```

---

## Applications

### Linear Regression

Solving the normal equations $X^T X \beta = X^T y$:

```python
# Generate synthetic data
rng = np.random.default_rng(42)
n_samples, n_features = 100, 3
X = rng.standard_normal((n_samples, n_features))
true_beta = np.array([2.0, -1.5, 0.5])
y = X @ true_beta + rng.normal(0, 0.5, n_samples)

# Add intercept column
X_with_intercept = np.column_stack([np.ones(n_samples), X])

# Solve normal equations
XTX = X_with_intercept.T @ X_with_intercept
XTy = X_with_intercept.T @ y
beta_hat = np.linalg.solve(XTX, XTy)

print("Estimated coefficients:")
print(f"  Intercept: {beta_hat[0]:.4f}")
for i, coef in enumerate(beta_hat[1:], 1):
    print(f"  Feature {i}: {coef:.4f}")

# Predictions
y_pred = X_with_intercept @ beta_hat
r_squared = 1 - np.sum((y - y_pred) ** 2) / np.sum((y - y.mean()) ** 2)
print(f"R² score: {r_squared:.4f}")
```

```{admonition} warning
:class: warning
For large datasets, computing $X^T X$ explicitly squares the condition number. Prefer `np.linalg.lstsq` (which uses SVD) for numerical stability in linear regression: `beta_hat = np.linalg.lstsq(X_with_intercept, y, rcond=None)[0]`.
```

### PCA via SVD

```python
def pca_svd(X, n_components):
    """PCA using SVD."""
    # Center the data
    X_centered = X - X.mean(axis=0)

    # SVD
    U, s, Vt = np.linalg.svd(X_centered, full_matrices=False)

    # Principal components (loadings)
    components = Vt[:n_components]

    # Projected data
    projected = X_centered @ components.T

    # Explained variance
    explained_var = s[:n_components] ** 2 / (X_centered.shape[0] - 1)
    total_var = np.sum(s ** 2) / (X_centered.shape[0] - 1)
    explained_ratio = explained_var / total_var

    return {
        'components': components,
        'projected': projected,
        'explained_variance_ratio': explained_ratio,
        'singular_values': s[:n_components]
    }

# Apply PCA
result = pca_svd(X, 2)
print(f"Explained variance ratio: {result['explained_variance_ratio']}")
print(f"Cumulative: {result['explained_variance_ratio'].sum():.4f}")
```

### Physics: Normal Modes of a Coupled Oscillator

```python
# Mass-spring system with 3 masses
m = 1.0  # mass
k = 1.0  # spring constant

# Stiffness matrix
K = np.array([[2*k, -k, 0],
              [-k, 2*k, -k],
              [0, -k, 2*k]])

# Mass matrix
M = m * np.eye(3)

# Solve generalized eigenvalue problem: K v = ω² M v
eigvals, eigvecs = np.linalg.eigh(K)  # M is identity here
ang_frequencies = np.sqrt(eigvals)
frequencies = ang_frequencies / (2 * np.pi)

print("Normal mode frequencies (Hz):", frequencies)
print("Mode shapes (columns of eigenvectors):")
print(eigvecs)
```

---

## Common Mistakes

### Mistake 1: Confusing `*` and `@` for Matrices

```python
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])

print("A * B (element-wise):\n", A * B)
print("\nA @ B (matrix product):\n", A @ B)
```

### Mistake 2: Forgetting Shape Constraints

```python
A = np.ones((3, 4))
B = np.ones((5, 2))

# WRONG — shape mismatch (3,4) @ (5,2) fails
try:
    C = A @ B
except ValueError as e:
    print(f"Error: {e}")

# RIGHT — inner dimensions must match
B = np.ones((4, 2))
C = A @ B  # (3, 4) @ (4, 2) = (3, 2)
```

### Mistake 3: Using Inverse Instead of Solve

```python
# SLOW and NUMERICALLY UNSTABLE
x = np.linalg.inv(A) @ b

# FAST and STABLE
x = np.linalg.solve(A, b)
```

### Mistake 4: Ignoring the Condition Number

```python
# Always check before solving
A = np.array([[1, 1], [1, 1.0001]])
if np.linalg.cond(A) > 1e12:
    print("Warning: Ill-conditioned system!")
else:
    x = np.linalg.solve(A, b)
```

---

## Performance Tips

1. **Use `@` operator.** It's cleaner and NumPy optimizes the dispatch path for matrix multiplication.

2. **Prefer `eigh` over `eig`** for symmetric matrices — it's 2-3x faster.

3. **Use `solve` instead of `inv`.** Computing the inverse is O(n³) and less stable. Solving directly is also O(n³) but with better constants and stability.

4. **Avoid computing `inv` for diagonal matrices.** Use element-wise division instead:

```python
# SLOW
x = np.linalg.inv(np.diag(d)) @ b

# FAST
x = b / d
```

5. **Use `np.linalg.matrix_power`** for repeated multiplication:

```python
A = np.array([[1, 2], [3, 4]])

# SLOW for large powers
A_10_slow = A @ A @ A @ A @ A @ A @ A @ A @ A @ A

# FAST
A_10_fast = np.linalg.matrix_power(A, 10)
```

6. **Use `out` parameter** in BLAS-level operations when available through `np.matmul`:

```python
result = np.empty((3, 3))
np.matmul(A, B, out=result)  # no re-allocation
```

---

## Review Questions

1. What is the difference between `A * B` and `A @ B` for 2D NumPy arrays?
2. Why is `np.linalg.solve(A, b)` preferred over `np.linalg.inv(A) @ b`?
3. Under what conditions does a matrix fail to have an inverse? How does the determinant relate to this?
4. What does an eigenvalue of zero tell you about a matrix?
5. Explain the relationship between SVD and PCA. How would you use SVD to perform dimensionality reduction?
6. What is a condition number and why is it important when solving linear systems?
7. When would you use Cholesky decomposition instead of LU?

---

## Summary

In this module, you learned:

- **Matrix multiplication** using `@`, `np.dot`, and `A.dot(B)` — distinct from element-wise `*`
- **Dot, cross, and outer products** for vectors
- **Matrix inverse** via `np.linalg.inv` and pseudo-inverse via `np.linalg.pinv`
- **Eigenvalues/eigenvectors** with `np.linalg.eig` and `np.linalg.eigh`
- **Singular Value Decomposition** — the most stable and general matrix factorization
- **Determinants** as volume scaling factors and singularity indicators
- **Solving linear systems** with `np.linalg.solve` (preferred) and related factorizations
- **QR, Cholesky, and LU decompositions** for specialized use cases
- **Norms and condition numbers** for assessing numerical stability
- **Real-world applications**: linear regression via normal equations, PCA via SVD, and physics simulations

In the next module, we'll explore random number generation and simulation — from basic distributions to Monte Carlo methods.

---

## Practice Exercises

**Exercise 1:** Create two 4×4 random matrices $A$ and $B$. Compute $AB$, $BA$, $A^T B$, and $A^{-1} B$. Verify that $(AB)^{-1} = B^{-1} A^{-1}$.

**Exercise 2:** Generate a $10 \times 10$ random matrix and compute its eigenvalues. Confirm that the sum of eigenvalues equals the trace (sum of diagonal elements) and the product of eigenvalues equals the determinant.

**Exercise 3:** Implement a function `power_iteration(A, n_iter=100)` that estimates the dominant eigenvalue and eigenvector using the power iteration method. Compare your result with `np.linalg.eig`.

**Exercise 4:** Create a $5 \times 5$ Hilbert matrix $H_{ij} = 1/(i+j+1)$. Compute its inverse, determinant, and condition number. What happens to the condition number as $n$ increases?

**Exercise 5:** Generate 50 data points from $y = 2x + 1 + \epsilon$ where $\epsilon \sim N(0, 0.5)$. Use `np.linalg.solve` to fit a linear regression model and compute $R^2$.

**Exercise 6:** Perform SVD on a $5 \times 5$ random matrix. Compute rank-1, rank-2, and rank-3 approximations. Measure the Frobenius norm error for each approximation and verify that the error decreases as rank increases.

**Exercise 7:** Implement PCA from scratch using SVD. Apply it to a 1000×5 dataset and reduce it to 2 dimensions. Compute the explained variance ratio of the first two components.
