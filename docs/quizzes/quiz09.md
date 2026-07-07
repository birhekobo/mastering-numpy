# Quiz 09: Array Manipulation

**Module 9** | 10 Questions

---

**1. Which function is used to change the shape of an array?**

A) `np.reshape()`  
B) `np.reform()`  
C) `np.modify_shape()`  
D) `np.change_shape()`

---

**2. True or False: `np.concatenate()` joins a sequence of arrays along an existing axis.**

---

**3. Fill in the blank:**

```python
result = np.___(arr1, arr2)   # stacks arrays vertically (row-wise)
```

---

**4. What does `np.split()` do?**

A) Divides an array into multiple sub-arrays  
B) Separates real and imaginary parts  
C) Splits an array by value ranges  
D) Drops NaN values from an array

---

**5. True or False: `np.flatten()` returns a copy, while `np.ravel()` returns a view when possible.**

---

**6. Fill in the blank:**

```python
reshaped = np.___(arr, newshape)   # changes the shape without changing data
```

---

**7. Which function returns the transpose of an array?**

A) `np.transpose()`  
B) `np.T()`  
C) `np.t()`  
D) `np.flip()`

---

**8. True or False: `np.hstack()` stacks arrays in sequence horizontally (column-wise).**

---

**9. Fill in the blank:**

```python
expanded = np.___(arr, axis=1)   # inserts a new axis at position 1
```

---

**10. What does `np.unique()` return?**

A) Sorted unique elements of an array  
B) The first occurrence of each element  
C) The count of each unique element  
D) A boolean mask of unique values

---

```{admonition} Tip
:class: tip

**Answer Key**
1. A  2. True  3. vstack  4. A  5. True  6. reshape  7. A  8. True  9. expand_dims  10. A
```
