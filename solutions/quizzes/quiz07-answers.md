# Quiz 07: Linear Algebra — Answer Key

**1. Which function computes the dot product?**
**Answer: A) `np.dot()`**
`np.dot()` computes the dot product of two arrays. The `@` operator is an alternative.

**2. True or False: `np.linalg.inv()` computes the inverse of a square matrix.**
**Answer: True**
`np.linalg.inv(A)` returns A^{-1} where A is square and non-singular.

**3. Fill in the blank: `det = np.linalg.___(arr)`**
**Answer: det**
`np.linalg.det()` computes the determinant of a matrix.

**4. What does `np.linalg.eig()` return?**
**Answer: C) A tuple of (eigenvalues, eigenvectors)**
`np.linalg.eig()` returns both eigenvalues and eigenvectors.

**5. True or False: `np.linalg.solve(A, b)` solves `Ax = b`.**
**Answer: True**
`np.linalg.solve(A, b)` solves the linear system using LU decomposition.

**6. Fill in the blank: `U, S, Vh = np.linalg.___(arr)`**
**Answer: svd**
`np.linalg.svd()` performs Singular Value Decomposition.

**7. Which function computes the matrix norm?**
**Answer: B) `np.linalg.norm()`**
`np.linalg.norm()` computes various matrix and vector norms.

**8. True or False: `np.linalg.qr()` computes QR decomposition.**
**Answer: True**
QR decomposition factors A = QR where Q is orthogonal and R is upper triangular.

**9. Fill in the blank: `result = np.___(a, b)`**
**Answer: matmul (or dot)**
Both `np.matmul()` and `np.dot()` compute the dot product.

**10. What does `np.linalg.matrix_power(M, 3)` compute?**
**Answer: C) M @ M @ M**
`matrix_power` computes repeated matrix multiplication (not element-wise).
