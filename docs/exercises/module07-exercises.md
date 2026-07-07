# Module 7: Linear Algebra with NumPy — Exercises

## Exercise 1: Matrix Multiplication
Given `A = np.array([[1, 2], [3, 4]])` and `B = np.array([[5, 6], [7, 8]])`, compute `A @ B` and `np.dot(A, B)`.

```{admonition} Tip
:class: tip
Both `@` and `np.dot()` perform matrix multiplication.
```

**Expected output:**
```
A @ B:
[[19 22]
 [43 50]]
```

## Exercise 2: Transpose and Inverse
Compute the transpose and inverse of `A = np.array([[2, 1], [5, 3]])`.

```{admonition} Tip
:class: tip
`A.T` for transpose, `np.linalg.inv(A)` for inverse.
```

**Expected output:**
```
Transpose:
[[2 5]
 [1 3]]
Inverse:
[[ 3. -1.]
 [-5.  2.]]
```

## Exercise 3: Determinant and Trace
Given `A = np.array([[4, 2, 1], [0, 3, -1], [2, 0, 5]])`, compute its determinant and trace.

```{admonition} Tip
:class: tip
`np.linalg.det(A)` and `np.trace(A)`.
```

**Expected output:**
```
det: 42.0
trace: 12
```

## Exercise 4: System of Linear Equations (2x2)
Solve the system:
```
2x + 3y = 8
4x + y  = 6
```

```{admonition} Tip
:class: tip
Set `A = np.array([[2, 3], [4, 1]])`, `b = np.array([8, 6])`, then `np.linalg.solve(A, b)`.
```

**Expected output:**
```
x = 1.0, y = 2.0
```

## Exercise 5: System of Linear Equations (3x3)
Solve:
```
 x +  y +  z =  6
2x -  y +  z =  3
 x + 2y -  z =  2
```

```{admonition} Tip
:class: tip
Same approach with 3x3 coefficient matrix.
```

**Expected output:**
```
x = 1.0, y = 2.0, z = 3.0
```

## Exercise 6: Eigenvalues and Eigenvectors
Compute eigenvalues and eigenvectors for `A = np.array([[3, 1], [1, 3]])`.

```{admonition} Tip
:class: tip
`np.linalg.eig(A)` returns eigenvalues and eigenvectors.
```

**Expected output:**
```
Eigenvalues: [4. 2.]
Eigenvectors:
[[ 0.70710678 -0.70710678]
 [ 0.70710678  0.70710678]]
```

## Exercise 7: Singular Value Decomposition (SVD)
Compute the SVD of `A = np.array([[1, 2], [3, 4], [5, 6]])`. Print U, S, and Vh.

```{admonition} Tip
:class: tip
`U, S, Vh = np.linalg.svd(A)`. Note `S` is a 1-D array of singular values.
```

**Expected output:**
```
U:
[[-0.2298477   0.88346102  0.40824829]
 [-0.52474482  0.24078249 -0.81649658]
 [-0.81964194 -0.40189603  0.40824829]]
S: [9.52551809 0.51430058]
Vh:
[[-0.61962948 -0.78489445]
 [-0.78489445  0.61962948]]
```

## Exercise 8: Matrix Rank
Given `A = np.array([[1, 2, 3], [2, 4, 6], [3, 6, 9]])`, compute the matrix rank using `np.linalg.matrix_rank`. Explain why it's rank-deficient.

```{admonition} Tip
:class: tip
Rows are linearly dependent (row2 = 2*row1, row3 = 3*row1).
```

**Expected output:**
```
Rank: 1
```

## Exercise 9: Least Squares Fit
Fit a line `y = mx + c` to the points `x = np.array([0, 1, 2, 3, 4])`, `y = np.array([1.1, 2.9, 4.8, 7.0, 9.2])` using `np.linalg.lstsq`.

```{admonition} Tip
:class: tip
Construct `A = np.vstack([x, np.ones(len(x))]).T` then `m, c = np.linalg.lstsq(A, y, rcond=None)[0]`.
```

**Expected output:**
```
Slope m: 2.04
Intercept c: 1.04
```

## Exercise 10: Norm and Condition Number
Given `A = np.array([[1, 2], [3, 4]])`, compute the Frobenius norm, the 2-norm, and the condition number.

```{admonition} Tip
:class: tip
`np.linalg.norm(A, 'fro')`, `np.linalg.norm(A, 2)`, `np.linalg.cond(A)`.
```

**Expected output:**
```
Frobenius norm: 5.47722558
2-norm: 5.4649857
Condition number: 14.93303437
```

## Exercise 11: Challenge — Linear Regression from Scratch
Given `X = np.array([[1, 1], [1, 2], [1, 3], [1, 4]])` (with intercept column) and `y = np.array([2.1, 4.0, 5.9, 8.2])`, compute the normal equation solution: `beta = (X^T X)^{-1} X^T y`. Compare with `np.linalg.lstsq`.

```{admonition} Tip
:class: tip
Use `beta = np.linalg.inv(X.T @ X) @ X.T @ y`. The first element is the intercept, the second is the slope.
```

**Expected output:**
```
Normal equation: [0.12 2.  ]
lstsq result:    [0.12 2.  ]
Match: True
```
