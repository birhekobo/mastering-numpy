# Module 7: Linear Algebra with NumPy — Solutions

## Exercise 1: Matrix Multiplication
```python
A = np.array([[1, 2], [3, 4]]); B = np.array([[5, 6], [7, 8]])
print("A @ B:\n", A @ B)
print("np.dot same:\n", np.dot(A, B))
```

## Exercise 2: Transpose and Inverse
```python
A = np.array([[2, 1], [5, 3]])
print("Transpose:\n", A.T)
print("Inverse:\n", np.linalg.inv(A))
```

## Exercise 3: Determinant and Trace
```python
A = np.array([[4, 2, 1], [0, 3, -1], [2, 0, 5]])
print("det:", np.linalg.det(A))
print("trace:", np.trace(A))
```

## Exercise 4: System of Linear Equations (2x2)
```python
A = np.array([[2, 3], [4, 1]]); b = np.array([8, 6])
x, y = np.linalg.solve(A, b)
print(f"x = {x:.1f}, y = {y:.1f}")
```

## Exercise 5: System of Linear Equations (3x3)
```python
A = np.array([[1, 1, 1], [2, -1, 1], [1, 2, -1]]); b = np.array([6, 3, 2])
x, y, z = np.linalg.solve(A, b)
print(f"x = {x:.1f}, y = {y:.1f}, z = {z:.1f}")
```

## Exercise 6: Eigenvalues and Eigenvectors
```python
A = np.array([[3, 1], [1, 3]])
vals, vecs = np.linalg.eig(A)
print("Eigenvalues:", vals)
print("Eigenvectors:\n", vecs)
```

## Exercise 7: Singular Value Decomposition (SVD)
```python
A = np.array([[1, 2], [3, 4], [5, 6]])
U, S, Vh = np.linalg.svd(A)
print("U:\n", U); print("S:", S); print("Vh:\n", Vh)
```

## Exercise 8: Matrix Rank
```python
A = np.array([[1, 2, 3], [2, 4, 6], [3, 6, 9]])
print("Rank:", np.linalg.matrix_rank(A))
```

## Exercise 9: Least Squares Fit
```python
x = np.array([0, 1, 2, 3, 4]); y = np.array([1.1, 2.9, 4.8, 7.0, 9.2])
A = np.vstack([x, np.ones(len(x))]).T
m, c = np.linalg.lstsq(A, y, rcond=None)[0]
print(f"Slope m: {m:.2f}, Intercept c: {c:.2f}")
```

## Exercise 10: Norm and Condition Number
```python
A = np.array([[1, 2], [3, 4]])
print("Frobenius norm:", np.linalg.norm(A, 'fro'))
print("2-norm:", np.linalg.norm(A, 2))
print("Condition number:", np.linalg.cond(A))
```

## Exercise 11: Challenge — Linear Regression from Scratch
```python
X = np.array([[1, 1], [1, 2], [1, 3], [1, 4]]); y = np.array([2.1, 4.0, 5.9, 8.2])
beta_ne = np.linalg.inv(X.T @ X) @ X.T @ y
beta_ls = np.linalg.lstsq(X, y, rcond=None)[0]
print("Normal equation:", beta_ne)
print("lstsq result:", beta_ls)
print("Match:", np.allclose(beta_ne, beta_ls))
```
