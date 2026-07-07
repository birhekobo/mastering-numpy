# Quiz 04: Indexing and Slicing

**Module 4** | 10 Questions

---

**1. How do you access the third element of a 1D NumPy array `arr`?**

A) `arr[3]`  
B) `arr[2]`  
C) `arr(2)`  
D) `arr{2}`

---

**2. True or False: Slicing a NumPy array returns a view of the original data, not a copy.**

---

**3. Fill in the blank:**

```python
arr = np.array([0, 1, 2, 3, 4, 5])
sub = arr[1:5:2]   # step size is ___
```

---

**4. What is fancy indexing in NumPy?**

A) Indexing using boolean masks or integer arrays  
B) Indexing with string labels  
C) Indexing using regular expressions  
D) Indexing with negative indices only

---

**5. True or False: Boolean indexing returns a copy of the data rather than a view.**

---

**6. Fill in the blank:**

```python
arr = np.array([1, 2, 3, 4, 5])
result = arr[arr ___ 3]   # selects elements greater than 3
```

---

**7. What does `arr[[1, 3, 4]]` return?**

A) Elements at indices 1, 3, and 4  
B) A slice from index 1 to 4  
C) A boolean mask  
D) A 2D subarray

---

**8. True or False: The ellipsis (`...`) in NumPy indexing is equivalent to as many colons as needed.**

---

**9. Fill in the blank:**

```python
arr = np.array([[1, 2], [3, 4], [5, 6]])
col = arr[:, ___]   # selects all rows, second column
```

---

**10. How do you select the top-left 2x2 submatrix from a 4x4 array?**

A) `arr[0:2, 0:2]`  
B) `arr[1:3, 1:3]`  
C) `arr[0:2][0:2]`  
D) `arr[[0,1], [0,1]]`

---

```{admonition} Tip
:class: tip

**Answer Key**
1. B  2. True  3. 2  4. A  5. True  6. >  7. A  8. True  9. 1  10. A
```
