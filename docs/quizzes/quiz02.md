# Quiz 02: NumPy Arrays

**Module 2** | 10 Questions

---

**1. What is the shape of a 1-dimensional NumPy array containing 5 elements?**

A) (5)  
B) (5,)  
C) [5]  
D) 5

---

**2. True or False: NumPy ndarrays are mutable (their elements can be changed after creation).**

---

**3. Fill in the blank:**

```python
arr = np.array([1, 2, 3])
print(arr.___)   # outputs: int64
```

---

**4. Which attribute returns the number of dimensions of an ndarray?**

A) `.size`  
B) `.shape`  
C) `.ndim`  
D) `.itemsize`

---

**5. True or False: An ndarray is a homogeneous multidimensional array of fixed-size items.**

---

**6. Fill in the blank:**

```python
arr = np.array([[1, 2], [3, 4]])
print(arr.___)   # outputs: (2, 2)
```

---

**7. Which of the following correctly creates a NumPy array from a list?**

A) `np.array([1, 2, 3])`  
B) `np.create([1, 2, 3])`  
C) `np.ndarray([1, 2, 3])`  
D) `np.list([1, 2, 3])`

---

**8. True or False: NumPy arrays use 1-based indexing, similar to MATLAB.**

---

**9. Fill in the blank:**

```python
arr = np.array([[1, 2], [3, 4]])
print(arr.___)   # outputs: 4
```

---

**10. What does the `.base` attribute of an ndarray indicate?**

A) The smallest value in the array  
B) The underlying data type  
C) The base object if memory is shared with another array  
D) The first element of the array

---

```{admonition} Tip
:class: tip

**Answer Key**
1. B  2. True  3. dtype  4. C  5. True  6. shape  7. A  8. False  9. size  10. C
```
