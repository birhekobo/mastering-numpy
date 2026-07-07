#import "../macros.typ": code-block, formula-block

== Matrix Operations
```python
A @ B               # matrix multiplication (Python 3.5+)
np.dot(A, B)        # dot product
A.T                 # transpose
np.linalg.inv(A)    # matrix inverse
```

== Determinant, Trace, and Rank
```python
np.linalg.det(A)          # determinant
np.trace(A)               # trace (sum of diagonal)
np.linalg.matrix_rank(A)  # matrix rank
```

== Solving Linear Systems
$A x = b quad --> quad x = A^{-1} b$
```python
x = np.linalg.solve(A, b)
```

== Eigenvalues and Eigenvectors
```python
eigenvalues, eigenvectors = np.linalg.eig(A)
```

For symmetric matrices (`eigh`) is faster:
```python
eigenvalues, eigenvectors = np.linalg.eigh(A)
```

== SVD Decomposition
$A = U Sigma V^T$
```python
U, S, Vh = np.linalg.svd(A)
```

== Least Squares
Fit $y = m x + c$:
```python
A = np.vstack([x, np.ones(len(x))]).T
m, c = np.linalg.lstsq(A, y, rcond=None)[0]
```

== Normal Equation
$beta = (X^T X)^{-1} X^T y$
```python
beta = np.linalg.inv(X.T @ X) @ X.T @ y
```

== Norms and Condition Number
```python
np.linalg.norm(A, 'fro')   # Frobenius norm
np.linalg.norm(A, 2)       # spectral norm
np.linalg.cond(A)          # condition number
```
