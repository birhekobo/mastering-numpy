# Quiz 05: Math Operations

**Module 5** | 10 Questions

---

**1. What does `np.add(arr1, arr2)` perform?**

A) Element-wise addition of two arrays  
B) Concatenation of two arrays  
C) Matrix addition only  
D) Appending arr2 to arr1

---

**2. True or False: Broadcasting allows arithmetic operations between arrays of different shapes under certain conditions.**

---

**3. Fill in the blank:**

```python
arr = np.array([1, 4, 9, 16])
result = np.___(arr)   # returns [1., 2., 3., 4.]
```

---

**4. What is broadcasting?**

A) A way to replicate arrays across dimensions  
B) A NumPy feature that enables operations on arrays with different shapes  
C) A method to send arrays over a network  
D) A type of array visualization

---

**5. True or False: `arr1 * arr2` performs element-wise multiplication (not matrix multiplication).**

---

**6. Fill in the blank:**

```python
result = np.___(arr1, arr2)   # performs matrix multiplication
```

---

**7. Which universal function computes the exponential (e^x)?**

A) `np.exp()`  
B) `np.exponential()`  
C) `np.e()`  
D) `np.pow()`

---

**8. True or False: Universal functions (ufuncs) operate element-wise on NumPy arrays.**

---

**9. Fill in the blank:**

```python
angles = np.array([0, np.pi/2])
result = np.___(angles)   # returns [0., 1.]
```

---

**10. What does `arr.sum()` do compared to `np.sum(arr)`?**

A) `arr.sum()` is a method; `np.sum(arr)` is a function — both compute the sum  
B) `arr.sum()` computes cumulative sum; `np.sum()` computes total sum  
C) `arr.sum()` only works on 1D arrays  
D) They produce different results

---

```{admonition} Tip
:class: tip

**Answer Key**
1. A  2. True  3. sqrt  4. B  5. True  6. matmul (or dot)  7. A  8. True  9. sin  10. A
```
