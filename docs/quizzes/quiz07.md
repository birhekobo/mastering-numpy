# Quiz 07: Linear Algebra

**Module 7** | 10 Questions

---

**1. Which function computes the dot product of two arrays?**

A) `np.dot()`  
B) `np.product()`  
C) `np.multiply()`  
D) `np.cross()`

---

**2. True or False: `np.linalg.inv()` computes the multiplicative inverse of a square matrix.**

---

**3. Fill in the blank:**

```python
arr = np.array([[1, 2], [3, 4]])
det = np.linalg.___(arr)   # computes the determinant
```

---

**4. What does `np.linalg.eig()` return?**

A) Only eigenvalues  
B) Only eigenvectors  
C) A tuple of (eigenvalues, eigenvectors)  
D) Eigenvalues and the inverse matrix

---

**5. True or False: `np.linalg.solve(A, b)` solves the linear system `Ax = b`.**

---

**6. Fill in the blank:**

```python
U, S, Vh = np.linalg.___(arr)   # Singular Value Decomposition
```

---

**7. Which function computes the matrix norm?**

A) `np.norm()`  
B) `np.linalg.norm()`  
C) `np.linalg.normalize()`  
D) `np.matrix_norm()`

---

**8. True or False: `np.linalg.qr()` computes the QR decomposition of a matrix.**

---

**9. Fill in the blank:**

```python
result = np.___(a, b)   # computes the dot product (alternative function)
```

---

**10. What does `np.linalg.matrix_power(M, 3)` compute?**

A) `M * M * M` (element-wise multiplication)  
B) `M` raised to the power of 3 element-wise  
C) `M @ M @ M` (matrix multiplication repeated 3 times)  
D) The cube root of `M`

---

```{admonition} Tip
:class: tip

**Answer Key**
1. A  2. True  3. det  4. C  5. True  6. svd  7. B  8. True  9. matmul (or dot)  10. C
```
