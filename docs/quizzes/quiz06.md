# Quiz 06: Statistics

**Module 6** | 10 Questions

---

**1. Which function computes the arithmetic mean of an array?**

A) `np.mean()`  
B) `np.average()`  
C) `np.median()`  
D) `np.mode()`

---

**2. True or False: `np.std()` computes the variance of an array.**

---

**3. Fill in the blank:**

```python
arr = np.array([1, 2, 3, 4, 5])
result = np.___(arr)   # returns 3.0
```

---

**4. What does `np.percentile(arr, 25)` return?**

A) The 25th smallest element  
B) The value below which 25% of the data falls  
C) The value above which 25% of the data falls  
D) The 25th element of the sorted array

---

**5. True or False: The `axis` parameter in NumPy statistical functions specifies the dimension along which the operation is performed.**

---

**6. Fill in the blank:**

```python
arr = np.array([[1, 2], [3, 4]])
result = arr.___(axis=0)   # returns [1, 2] (minimum along columns)
```

---

**7. Which function computes the product of all array elements?**

A) `np.prod()`  
B) `np.product()`  
C) `np.mul()`  
D) `np.cumprod()`

---

**8. True or False: `np.nanmean()` computes the mean while ignoring NaN values.**

---

**9. Fill in the blank:**

```python
result = np.___(arr)   # returns the correlation coefficient matrix
```

---

**10. What does `np.var()` compute?**

A) Standard deviation  
B) Variance  
C) Covariance  
D) Mean squared error

---

```{admonition} Tip
:class: tip

**Answer Key**
1. A  2. False  3. median  4. B  5. True  6. min  7. A  8. True  9. corrcoef  10. B
```
